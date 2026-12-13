#include "nn/builders.hpp"
#include "nn/error.hpp"
#include "nn/place.hpp"
#include "nn/transformer.hpp"
#include "place_internal.hpp"
#include "placement_plan.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace nn {
namespace {

constexpr uint32_t kMagic = 0x314E4E43u;
constexpr uint32_t kVersion = 1u;
constexpr uint32_t kVersionAdamW = 2u;
constexpr uint32_t kVersionExt = 3u;
constexpr uint32_t kVersionExtAdamW = 4u;
constexpr uint32_t kVersionBert = 5u;
constexpr uint32_t kVersionBertAdamW = 6u;
constexpr uint32_t kVersionBias = 7u;
constexpr uint32_t kVersionBiasAdamW = 8u;
constexpr uint32_t kKindSgd = 1u;
constexpr uint32_t kKindAdamW = 2u;
constexpr uint32_t kFloat32 = 1u;

constexpr size_t kWriteBufferBytes = 4u << 20;
constexpr size_t kReadBufferBytes = 64u << 10;

bool host_is_little_endian() {
  const uint32_t v = 1u;
  uint8_t b = 0;
  std::memcpy(&b, &v, 1);
  return b == 1u;
}

void write_all(int fd, const uint8_t* data, size_t n) {
  while (n > 0) {
    const ssize_t wrote = ::write(fd, data, n);
    if (wrote < 0) {
      if (errno == EINTR) continue;
      throw Error(std::string("checkpoint write: ") + std::strerror(errno));
    }
    data += wrote;
    n -= static_cast<size_t>(wrote);
  }
}

void pread_all(int fd, uint8_t* dst, size_t n, uint64_t offset) {
  while (n > 0) {
    const ssize_t got = ::pread(fd, dst, n, static_cast<off_t>(offset));
    if (got < 0) {
      if (errno == EINTR) continue;
      throw Error("truncated checkpoint");
    }
    if (got == 0) throw Error("truncated checkpoint");
    dst += got;
    offset += static_cast<uint64_t>(got);
    n -= static_cast<size_t>(got);
  }
}

class FileByteWriter {
 public:
  explicit FileByteWriter(const std::filesystem::path& path)
      : path_(path), tmp_(path.string() + ".tmp") {
    fd_ = ::open(tmp_.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd_ < 0) throw Error(std::string("checkpoint write: ") + std::strerror(errno));
    buf_.reserve(kWriteBufferBytes);
  }

  ~FileByteWriter() {
    if (fd_ >= 0) {
      ::close(fd_);
      ::unlink(tmp_.c_str());
    }
  }

  FileByteWriter(const FileByteWriter&) = delete;
  FileByteWriter& operator=(const FileByteWriter&) = delete;

  void raw(const uint8_t* data, size_t n) {
    if (n == 0) return;
    if (buf_.size() + n <= kWriteBufferBytes) {
      buf_.insert(buf_.end(), data, data + n);
      pos_ += n;
      return;
    }
    flush();
    if (n >= kWriteBufferBytes) {
      write_all(fd_, data, n);
      pos_ += n;
      return;
    }
    buf_.insert(buf_.end(), data, data + n);
    pos_ += n;
  }

  void u32(uint32_t value) {
    const uint8_t b[4] = {
        static_cast<uint8_t>(value),
        static_cast<uint8_t>(value >> 8),
        static_cast<uint8_t>(value >> 16),
        static_cast<uint8_t>(value >> 24),
    };
    raw(b, 4);
  }

  void u64(uint64_t value) {
    u32(static_cast<uint32_t>(value));
    u32(static_cast<uint32_t>(value >> 32));
  }

  void i32(int32_t value) { u32(static_cast<uint32_t>(value)); }

  void f32(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    u32(bits);
  }

  void pad8() {
    const size_t rem = static_cast<size_t>(pos_ % 8u);
    if (rem == 0) return;
    const uint8_t zeros[8] = {};
    raw(zeros, 8u - rem);
  }

  void str(const std::string& value) {
    if (value.size() > 256) throw Error("checkpoint tensor mismatch: name");
    u32(static_cast<uint32_t>(value.size()));
    raw(reinterpret_cast<const uint8_t*>(value.data()), value.size());
    pad8();
  }

  void shape(const std::vector<int>& dims) {
    u32(static_cast<uint32_t>(dims.size()));
    for (int dim : dims) i32(dim);
    pad8();
  }

  void f32s(const float* values, size_t count) {
    if (count == 0) return;
    if (host_is_little_endian()) {
      raw(reinterpret_cast<const uint8_t*>(values), count * sizeof(float));
      return;
    }
    for (size_t i = 0; i < count; ++i) f32(values[i]);
  }

  void f32s(const std::vector<float>& values) { f32s(values.data(), values.size()); }

  void tensor_f32s(const Tensor& tensor) {
    if (tensor.place() == Place::Cpu && tensor.dtype() == DType::Float32 && !tensor.is_lazy_zero()) {
      f32s(tensor.data(), static_cast<size_t>(tensor.numel()));
      return;
    }
    const std::vector<float> host = tensor.to_host();
    f32s(host);
  }

  void commit() {
    flush();
    if (::fsync(fd_) != 0) throw Error(std::string("checkpoint write: ") + std::strerror(errno));
    if (::close(fd_) != 0) {
      fd_ = -1;
      ::unlink(tmp_.c_str());
      throw Error(std::string("checkpoint write: ") + std::strerror(errno));
    }
    fd_ = -1;
    std::filesystem::rename(tmp_, path_);
  }

 private:
  void flush() {
    if (buf_.empty()) return;
    write_all(fd_, buf_.data(), buf_.size());
    buf_.clear();
  }

  std::filesystem::path path_;
  std::filesystem::path tmp_;
  int fd_ = -1;
  std::vector<uint8_t> buf_;
  uint64_t pos_ = 0;
};

class FileByteReader {
 public:
  explicit FileByteReader(const std::filesystem::path& path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw Error("truncated checkpoint");
    struct stat st {};
    if (::fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 32) {
      ::close(fd_);
      fd_ = -1;
      throw Error("truncated checkpoint");
    }
    size_ = static_cast<uint64_t>(st.st_size);
    buf_.resize(kReadBufferBytes);
  }

  ~FileByteReader() {
    if (fd_ >= 0) ::close(fd_);
  }

  FileByteReader(const FileByteReader&) = delete;
  FileByteReader& operator=(const FileByteReader&) = delete;

  uint64_t pos() const { return pos_; }
  uint64_t remaining() const { return size_ - pos_; }

  void read_bytes(uint8_t* dst, size_t n) {
    need(n);
    while (n > 0) {
      if (pos_ < buf_start_ || pos_ >= buf_end_) refill();
      const size_t avail = static_cast<size_t>(buf_end_ - pos_);
      const size_t take = std::min(n, avail);
      std::memcpy(dst, buf_.data() + static_cast<size_t>(pos_ - buf_start_), take);
      dst += take;
      pos_ += take;
      n -= take;
    }
  }

  uint32_t u32() {
    uint8_t b[4];
    read_bytes(b, 4);
    return static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
           (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
  }

  uint64_t u64() {
    const uint64_t low = u32();
    const uint64_t high = u32();
    return low | (high << 32);
  }

  int32_t i32() { return static_cast<int32_t>(u32()); }

  float f32() {
    const uint32_t bits = u32();
    float value = 0.f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }

  void skip(uint64_t n) {
    need(n);
    pos_ += n;
  }

  void pad8() {
    const uint64_t rem = pos_ % 8u;
    if (rem != 0) skip(8u - rem);
  }

  std::string str() {
    const uint32_t len = u32();
    if (len > 256) throw Error("checkpoint tensor mismatch: name");
    std::string value(len, '\0');
    if (len > 0) read_bytes(reinterpret_cast<uint8_t*>(value.data()), len);
    pad8();
    return value;
  }

  std::vector<int> shape() {
    const uint32_t rank = u32();
    if (rank != 1 && rank != 2 && rank != 4) throw Error("checkpoint tensor mismatch: rank");
    if (rank > remaining() / 4u) throw Error("truncated checkpoint");
    std::vector<int> dims(rank);
    for (uint32_t i = 0; i < rank; ++i) dims[i] = i32();
    pad8();
    return dims;
  }

  uint64_t skip_f32s(uint32_t count) {
    const uint64_t bytes = static_cast<uint64_t>(count) * 4u;
    need(bytes);
    const uint64_t offset = pos_;
    pos_ += bytes;
    return offset;
  }

  void read_f32s_at(uint64_t offset, float* dst, uint32_t count) const {
    if (count == 0) return;
    const size_t bytes = static_cast<size_t>(count) * sizeof(float);
    if (offset > size_ || bytes > size_ - offset) throw Error("truncated checkpoint");
    if (host_is_little_endian()) {
      pread_all(fd_, reinterpret_cast<uint8_t*>(dst), bytes, offset);
      return;
    }
    std::vector<uint8_t> raw(bytes);
    pread_all(fd_, raw.data(), bytes, offset);
    for (uint32_t i = 0; i < count; ++i) {
      const size_t j = static_cast<size_t>(i) * 4u;
      const uint32_t bits = static_cast<uint32_t>(raw[j]) | (static_cast<uint32_t>(raw[j + 1]) << 8) |
                            (static_cast<uint32_t>(raw[j + 2]) << 16) |
                            (static_cast<uint32_t>(raw[j + 3]) << 24);
      std::memcpy(&dst[i], &bits, sizeof(float));
    }
  }

 private:
  void need(uint64_t n) const {
    if (n > size_ - pos_) throw Error("truncated checkpoint");
  }

  void refill() {
    const size_t chunk = static_cast<size_t>(std::min<uint64_t>(buf_.size(), size_ - pos_));
    pread_all(fd_, buf_.data(), chunk, pos_);
    buf_start_ = pos_;
    buf_end_ = pos_ + chunk;
  }

  int fd_ = -1;
  uint64_t size_ = 0;
  uint64_t pos_ = 0;
  std::vector<uint8_t> buf_;
  uint64_t buf_start_ = 0;
  uint64_t buf_end_ = 0;
};

struct ParsedParamMeta {
  std::string name;
  std::vector<int> shape;
  uint32_t numel = 0;
  uint64_t data_offset = 0;
};

struct ParsedBnMeta {
  std::string prefix;
  uint64_t batches = 0;
  uint32_t channels = 0;
  uint64_t mean_offset = 0;
  uint64_t var_offset = 0;
};

struct ParsedOptMeta {
  float learning_rate = 0.f;
  float momentum = 0.f;
  std::vector<uint32_t> numels;
  std::vector<uint64_t> offsets;
};

struct ParsedAdamGroupMeta {
  float weight_decay = 0.f;
  std::vector<uint32_t> numels;
  std::vector<uint64_t> m_offsets;
  std::vector<uint64_t> v_offsets;
};

struct ParsedAdamWMeta {
  float lr = 0.f;
  float beta1 = 0.f;
  float beta2 = 0.f;
  float eps = 0.f;
  std::vector<ParsedAdamGroupMeta> groups;
};

struct Header {
  uint32_t version = 0;
  uint32_t family = 0;
  uint32_t training = 0;
  uint64_t step = 0;
  uint32_t optimizer_present = 0;
};

int64_t product(const std::vector<int>& shape) {
  int64_t n = 1;
  for (int dim : shape) {
    if (dim < 1) return -1;
    n *= dim;
  }
  return n;
}

std::string strip_suffix(const std::string& name, const std::string& suffix) {
  if (name.size() < suffix.size() || name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) {
    return {};
  }
  return name.substr(0, name.size() - suffix.size());
}

void load_tensor_from_file(const FileByteReader& reader, uint64_t offset, uint32_t numel, Tensor& dst,
                           std::vector<float>& staging, Context& ctx) {
  if (dst.place() == Place::Cpu && dst.dtype() == DType::Float32) {
    reader.read_f32s_at(offset, dst.data(), numel);
    return;
  }
  staging.resize(numel);
  reader.read_f32s_at(offset, staging.data(), numel);
  dst.copy_from_host(staging.data(), static_cast<int64_t>(numel));
  ctx.synchronize();
}

Header read_header(FileByteReader& reader, uint32_t max_version = kVersionBiasAdamW) {
  const uint32_t magic = reader.u32();
  if (magic != kMagic) throw Error("bad checkpoint magic");
  const uint32_t version = reader.u32();
  if (version < 1u || version > max_version) {
    throw Error("unsupported checkpoint version " + std::to_string(version));
  }
  Header header;
  header.version = version;
  header.family = reader.u32();
  header.training = reader.u32();
  header.step = reader.u64();
  header.optimizer_present = reader.u32();
  const uint32_t reserved = reader.u32();
  if (reserved != 0 || header.training > 1 || header.optimizer_present > 1) {
    throw Error("bad checkpoint header");
  }
  if (header.family < 1 || header.family > 6) throw Error("bad checkpoint family");
  return header;
}

bool transformer_extended(const TransformerConfig& config) {
  const bool wide = config.head_dim > 0 &&
                    (config.d_model % config.num_heads != 0 || config.head_dim != config.d_model / config.num_heads);
  const bool grouped = config.num_kv_heads > 0 && config.num_kv_heads != config.num_heads;
  return wide || grouped || config.qk_norm || config.rope_theta != 10000.f || config.rms_eps != 1e-5f;
}

bool transformer_bert(const TransformerConfig& config) {
  return !config.causal || config.type_vocab_size != 0;
}

bool transformer_v7(const TransformerConfig& config) {
  if (config.qkv_bias != config.bias || config.attn_out_bias != config.bias ||
      config.mlp_bias != config.bias || config.lm_head_bias != config.bias) {
    return true;
  }
  if (config.gelu_tanh || config.rope_dims != 0 || config.sliding_window != 0 || config.rope_scaling != 0) {
    return true;
  }
  return config.post_norm || config.embed_norm || !config.final_norm || config.mlm_head;
}

uint32_t transformer_file_version(const TransformerConfig& config, bool kind_word) {
  if (transformer_v7(config)) return kind_word ? kVersionBiasAdamW : kVersionBias;
  if (transformer_bert(config)) return kind_word ? kVersionBertAdamW : kVersionBert;
  if (!transformer_extended(config)) return kind_word ? kVersionAdamW : kVersion;
  return kind_word ? kVersionExtAdamW : kVersionExt;
}

std::variant<MlpConfig, ConvConfig, ResNetConfig, ConvResNetConfig, RnnConfig, TransformerConfig>
read_config(FileByteReader& reader, uint32_t family, uint32_t version) {
  if (family == 1) {
    MlpConfig config;
    config.input_size = reader.i32();
    config.output_size = reader.i32();
    config.activation = static_cast<Activation>(reader.u32());
    const uint32_t hidden_count = reader.u32();
    if (hidden_count > 1000000u) throw Error("truncated checkpoint");
    config.hidden.resize(hidden_count);
    for (uint32_t i = 0; i < hidden_count; ++i) config.hidden[i] = reader.i32();
    reader.pad8();
    validate(config);
    return config;
  }
  if (family == 2) {
    ConvConfig config;
    config.in_channels = reader.i32();
    config.in_height = reader.i32();
    config.in_width = reader.i32();
    config.pool.kernel = reader.i32();
    config.pool.stride = reader.i32();
    const uint32_t conv_count = reader.u32();
    if (conv_count > 1000000u) throw Error("truncated checkpoint");
    config.convs.resize(conv_count);
    for (uint32_t i = 0; i < conv_count; ++i) {
      config.convs[i].out_channels = reader.i32();
      config.convs[i].kernel = reader.i32();
      config.convs[i].stride = reader.i32();
      config.convs[i].pad = reader.i32();
    }
    const uint32_t fc_count = reader.u32();
    if (fc_count > 1000000u) throw Error("truncated checkpoint");
    config.fc.resize(fc_count);
    for (uint32_t i = 0; i < fc_count; ++i) config.fc[i] = reader.i32();
    reader.pad8();
    validate(config);
    return config;
  }
  if (family == 3) {
    ResNetConfig config;
    config.in_channels = reader.i32();
    config.in_height = reader.i32();
    config.in_width = reader.i32();
    config.stem_channels = reader.i32();
    config.output_size = reader.i32();
    const uint32_t stage_count = reader.u32();
    if (stage_count > 1000000u) throw Error("truncated checkpoint");
    config.blocks_per_stage.resize(stage_count);
    config.stage_widths.resize(stage_count);
    for (uint32_t i = 0; i < stage_count; ++i) {
      config.blocks_per_stage[i] = reader.i32();
      config.stage_widths[i] = reader.i32();
    }
    reader.pad8();
    validate(config);
    return config;
  }
  if (family == 4) {
    ConvResNetConfig config;
    config.in_channels = reader.i32();
    config.in_height = reader.i32();
    config.in_width = reader.i32();
    config.stem_channels = reader.i32();
    config.pool.kernel = reader.i32();
    config.pool.stride = reader.i32();
    const uint32_t conv_count = reader.u32();
    if (conv_count > 1000000u) throw Error("truncated checkpoint");
    config.convs.resize(conv_count);
    for (uint32_t i = 0; i < conv_count; ++i) {
      config.convs[i].out_channels = reader.i32();
      config.convs[i].kernel = reader.i32();
      config.convs[i].stride = reader.i32();
      config.convs[i].pad = reader.i32();
    }
    const uint32_t stage_count = reader.u32();
    if (stage_count > 1000000u) throw Error("truncated checkpoint");
    config.blocks_per_stage.resize(stage_count);
    config.stage_widths.resize(stage_count);
    for (uint32_t i = 0; i < stage_count; ++i) {
      config.blocks_per_stage[i] = reader.i32();
      config.stage_widths[i] = reader.i32();
    }
    const uint32_t fc_count = reader.u32();
    if (fc_count > 1000000u) throw Error("truncated checkpoint");
    config.fc.resize(fc_count);
    for (uint32_t i = 0; i < fc_count; ++i) config.fc[i] = reader.i32();
    reader.pad8();
    validate(config);
    return config;
  }
  if (family == 5) {
    RnnConfig config;
    config.input_size = reader.i32();
    config.output_size = reader.i32();
    const uint32_t hidden_count = reader.u32();
    if (hidden_count > 1000000u) throw Error("truncated checkpoint");
    config.hidden.resize(hidden_count);
    for (uint32_t i = 0; i < hidden_count; ++i) config.hidden[i] = reader.i32();
    reader.pad8();
    validate(config);
    return config;
  }
  if (family == 6) {
    TransformerConfig config;
    config.vocab_size = reader.i32();
    config.d_model = reader.i32();
    config.num_heads = reader.i32();
    config.num_layers = reader.i32();
    config.d_ff = reader.i32();
    config.max_seq_len = reader.i32();
    config.dropout = reader.f32();
    config.tie_embeddings = reader.u32() != 0;
    config.bias = reader.u32() != 0;
    config.qkv_bias = config.bias;
    config.attn_out_bias = config.bias;
    config.mlp_bias = config.bias;
    config.lm_head_bias = config.bias;
    config.activation = static_cast<TransformerActivation>(reader.u32());
    config.positional = static_cast<PositionalEncoding>(reader.u32());
    if (version >= kVersionBias) {
      config.head_dim = reader.i32();
      config.num_kv_heads = reader.i32();
      config.qk_norm = reader.u32() != 0;
      config.rope_theta = reader.f32();
      config.rms_eps = reader.f32();
      config.causal = reader.u32() != 0;
      config.type_vocab_size = reader.i32();
      config.qkv_bias = reader.u32() != 0;
      config.attn_out_bias = reader.u32() != 0;
      config.mlp_bias = reader.u32() != 0;
      config.lm_head_bias = reader.u32() != 0;
      config.gelu_tanh = reader.u32() != 0;
      config.rope_dims = reader.i32();
      config.sliding_window = reader.i32();
      config.rope_scaling = reader.u32();
      config.rope_factor = reader.f32();
      config.rope_low_freq_factor = reader.f32();
      config.rope_high_freq_factor = reader.f32();
      config.rope_original_context = reader.i32();
      config.post_norm = reader.u32() != 0;
      config.embed_norm = reader.u32() != 0;
      config.embed_norm_eps = reader.f32();
      config.final_norm = reader.u32() != 0;
      config.mlm_head = reader.u32() != 0;
      config.split_bias = true;
    } else if (version >= kVersionBert) {
      config.head_dim = reader.i32();
      config.num_kv_heads = reader.i32();
      config.qk_norm = reader.u32() != 0;
      config.rope_theta = reader.f32();
      config.rms_eps = reader.f32();
      config.causal = reader.u32() != 0;
      config.type_vocab_size = reader.i32();
    } else if (version >= kVersionExt) {
      config.head_dim = reader.i32();
      config.num_kv_heads = reader.i32();
      config.qk_norm = reader.u32() != 0;
      config.rope_theta = reader.f32();
      config.rms_eps = reader.f32();
    }
    reader.pad8();
    validate(config);
    return config;
  }
  throw Error("bad checkpoint family");
}

std::vector<ParsedParamMeta> read_params_meta(FileByteReader& reader, uint32_t* count_out) {
  const uint32_t count = reader.u32();
  reader.u32();
  if (count > 1000000u) throw Error("truncated checkpoint");
  std::vector<ParsedParamMeta> params(count);
  for (uint32_t i = 0; i < count; ++i) {
    params[i].name = reader.str();
    params[i].shape = reader.shape();
    const uint32_t dtype = reader.u32();
    const uint32_t numel = reader.u32();
    if (dtype != kFloat32 || product(params[i].shape) != static_cast<int64_t>(numel)) {
      throw Error("checkpoint tensor mismatch: " + params[i].name);
    }
    params[i].numel = numel;
    params[i].data_offset = reader.skip_f32s(numel);
    reader.pad8();
  }
  *count_out = count;
  return params;
}

std::vector<ParsedBnMeta> read_bn_meta(FileByteReader& reader) {
  const uint32_t count = reader.u32();
  reader.u32();
  if (count > 1000000u) throw Error("truncated checkpoint");
  std::vector<ParsedBnMeta> layers(count);
  for (uint32_t i = 0; i < count; ++i) {
    layers[i].prefix = reader.str();
    layers[i].batches = reader.u64();
    const uint32_t channels = reader.u32();
    reader.u32();
    if (channels == 0 || channels > 1000000u) throw Error("checkpoint tensor mismatch: " + layers[i].prefix);
    layers[i].channels = channels;
    layers[i].mean_offset = reader.skip_f32s(channels);
    layers[i].var_offset = reader.skip_f32s(channels);
    reader.pad8();
  }
  return layers;
}

ParsedOptMeta read_opt_meta(FileByteReader& reader, const std::vector<ParsedParamMeta>& params) {
  ParsedOptMeta opt;
  opt.learning_rate = reader.f32();
  opt.momentum = reader.f32();
  const uint32_t count = reader.u32();
  reader.u32();
  if (count != params.size()) throw Error("optimizer state mismatch");
  opt.numels.resize(count);
  opt.offsets.resize(count);
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t numel = reader.u32();
    reader.u32();
    if (numel != params[i].numel) throw Error("optimizer state mismatch");
    opt.numels[i] = numel;
    opt.offsets[i] = reader.skip_f32s(numel);
    reader.pad8();
  }
  return opt;
}

ParsedAdamWMeta read_adamw_meta(FileByteReader& reader, const std::vector<ParsedParamMeta>& params) {
  ParsedAdamWMeta opt;
  opt.lr = reader.f32();
  opt.beta1 = reader.f32();
  opt.beta2 = reader.f32();
  opt.eps = reader.f32();
  const uint32_t group_count = reader.u32();
  if (reader.u32() != 0) throw Error("optimizer state mismatch");
  if (group_count == 0 || group_count > 1000000u) throw Error("optimizer state mismatch");
  opt.groups.resize(group_count);
  size_t seen = 0;
  for (uint32_t g = 0; g < group_count; ++g) {
    opt.groups[g].weight_decay = reader.f32();
    const uint32_t param_count = reader.u32();
    if (param_count == 0 || param_count > 1000000u) throw Error("optimizer state mismatch");
    if (seen + param_count > params.size()) throw Error("optimizer state mismatch");
    opt.groups[g].numels.resize(param_count);
    opt.groups[g].m_offsets.resize(param_count);
    opt.groups[g].v_offsets.resize(param_count);
    for (uint32_t i = 0; i < param_count; ++i) {
      const uint32_t numel_m = reader.u32();
      if (reader.u32() != 0) throw Error("optimizer state mismatch");
      if (seen >= params.size() || numel_m != params[seen].numel) {
        throw Error("optimizer state mismatch");
      }
      opt.groups[g].numels[i] = numel_m;
      opt.groups[g].m_offsets[i] = reader.skip_f32s(numel_m);
      reader.pad8();
      const uint32_t numel_v = reader.u32();
      if (reader.u32() != 0 || numel_v != numel_m) throw Error("optimizer state mismatch");
      opt.groups[g].v_offsets[i] = reader.skip_f32s(numel_v);
      reader.pad8();
      ++seen;
    }
  }
  if (seen != params.size()) throw Error("optimizer state mismatch");
  return opt;
}

void require_match(const ParsedParamMeta& parsed, const NamedParam& param) {
  if (parsed.name != param.name || parsed.shape != param.value->shape() ||
      static_cast<int64_t>(parsed.numel) != param.value->numel()) {
    throw Error("checkpoint tensor mismatch: " + parsed.name);
  }
}

void write_extended_config(FileByteWriter& writer, const TransformerConfig& config) {
  writer.i32(config.head_dim);
  writer.i32(config.num_kv_heads);
  writer.u32(config.qk_norm ? 1u : 0u);
  writer.f32(config.rope_theta);
  writer.f32(config.rms_eps);
}

void write_bias_tail(FileByteWriter& writer, const TransformerConfig& config) {
  writer.u32(config.qkv_bias ? 1u : 0u);
  writer.u32(config.attn_out_bias ? 1u : 0u);
  writer.u32(config.mlp_bias ? 1u : 0u);
  writer.u32(config.lm_head_bias ? 1u : 0u);
  writer.u32(config.gelu_tanh ? 1u : 0u);
  writer.i32(config.rope_dims);
  writer.i32(config.sliding_window);
  writer.u32(config.rope_scaling);
  writer.f32(config.rope_factor);
  writer.f32(config.rope_low_freq_factor);
  writer.f32(config.rope_high_freq_factor);
  writer.i32(config.rope_original_context);
  writer.u32(config.post_norm ? 1u : 0u);
  writer.u32(config.embed_norm ? 1u : 0u);
  writer.f32(config.embed_norm_eps);
  writer.u32(config.final_norm ? 1u : 0u);
  writer.u32(config.mlm_head ? 1u : 0u);
}

void write_transformer_config(FileByteWriter& writer, const TransformerConfig& config, uint32_t version) {
  writer.i32(config.vocab_size);
  writer.i32(config.d_model);
  writer.i32(config.num_heads);
  writer.i32(config.num_layers);
  writer.i32(config.d_ff);
  writer.i32(config.max_seq_len);
  writer.f32(config.dropout);
  writer.u32(config.tie_embeddings ? 1u : 0u);
  writer.u32(config.bias ? 1u : 0u);
  writer.u32(static_cast<uint32_t>(config.activation));
  writer.u32(static_cast<uint32_t>(config.positional));
  if (version >= kVersionBias) {
    write_extended_config(writer, config);
    writer.u32(config.causal ? 1u : 0u);
    writer.i32(config.type_vocab_size);
    write_bias_tail(writer, config);
  } else if (version >= kVersionBert) {
    write_extended_config(writer, config);
    writer.u32(config.causal ? 1u : 0u);
    writer.i32(config.type_vocab_size);
  } else if (version >= kVersionExt) {
    write_extended_config(writer, config);
  }
}

void write_params(FileByteWriter& writer, const std::vector<NamedParam>& params) {
  writer.u32(static_cast<uint32_t>(params.size()));
  writer.u32(0);
  for (const NamedParam& param : params) {
    writer.str(param.name);
    writer.shape(param.value->shape());
    writer.u32(kFloat32);
    writer.u32(static_cast<uint32_t>(param.value->numel()));
    writer.tensor_f32s(*param.value);
    writer.pad8();
  }
}

void write_bn(FileByteWriter& writer, const std::vector<NamedBuffer>& buffers) {
  if (buffers.size() % 2 != 0) throw Error("checkpoint tensor mismatch: batch-norm buffers");
  writer.u32(static_cast<uint32_t>(buffers.size() / 2));
  writer.u32(0);
  for (size_t i = 0; i < buffers.size(); i += 2) {
    const std::string mean_prefix = strip_suffix(buffers[i].name, ".running_mean");
    const std::string var_prefix = strip_suffix(buffers[i + 1].name, ".running_var");
    if (mean_prefix.empty() || mean_prefix != var_prefix) {
      throw Error("checkpoint tensor mismatch: " + buffers[i].name);
    }
    writer.str(mean_prefix);
    writer.u64(*buffers[i].batches);
    writer.u32(static_cast<uint32_t>(buffers[i].value->numel()));
    writer.u32(0);
    writer.tensor_f32s(*buffers[i].value);
    writer.tensor_f32s(*buffers[i + 1].value);
    writer.pad8();
  }
}

void write_sgd(FileByteWriter& writer, const Sgd& optimizer) {
  writer.f32(optimizer.learning_rate());
  writer.f32(optimizer.momentum());
  writer.u32(static_cast<uint32_t>(optimizer.velocity().size()));
  writer.u32(0);
  for (const Tensor& velocity : optimizer.velocity()) {
    writer.u32(static_cast<uint32_t>(velocity.numel()));
    writer.u32(0);
    writer.tensor_f32s(velocity);
    writer.pad8();
  }
}

void require_owned_by(const Network& network, const std::vector<NamedParam>& params) {
  const std::vector<NamedParam> mine = network.parameters();
  if (mine.size() != params.size()) throw Error("optimizer does not belong to this network");
  for (size_t i = 0; i < mine.size(); ++i) {
    if (mine[i].value != params[i].value) throw Error("optimizer does not belong to this network");
  }
}

std::vector<NamedParam> flat_params(const AdamW& optimizer) {
  std::vector<NamedParam> params;
  for (const AdamWGroup& group : optimizer.groups()) {
    params.insert(params.end(), group.params.begin(), group.params.end());
  }
  return params;
}

void write_optimizer_sgd(FileByteWriter& writer, const Sgd& optimizer) {
  write_sgd(writer, optimizer);
}

void write_optimizer_adamw(FileByteWriter& writer, const AdamW& optimizer) {
  writer.u32(kKindAdamW);
  writer.f32(optimizer.learning_rate());
  writer.f32(optimizer.beta1());
  writer.f32(optimizer.beta2());
  writer.f32(optimizer.eps());
  const std::vector<AdamWGroup>& groups = optimizer.groups();
  writer.u32(static_cast<uint32_t>(groups.size()));
  writer.u32(0);
  size_t flat = 0;
  for (const AdamWGroup& group : groups) {
    writer.f32(group.weight_decay);
    writer.u32(static_cast<uint32_t>(group.params.size()));
    for (const NamedParam& param : group.params) {
      if (flat >= optimizer.m().size() || flat >= optimizer.v().size() || param.value == nullptr) {
        throw Error("optimizer state mismatch");
      }
      const Tensor& m_t = optimizer.m()[flat];
      const Tensor& v_t = optimizer.v()[flat];
      if (m_t.numel() != param.value->numel() || v_t.numel() != m_t.numel()) {
        throw Error("optimizer state mismatch");
      }
      writer.u32(static_cast<uint32_t>(m_t.numel()));
      writer.u32(0);
      writer.tensor_f32s(m_t);
      writer.pad8();
      writer.u32(static_cast<uint32_t>(v_t.numel()));
      writer.u32(0);
      writer.tensor_f32s(v_t);
      writer.pad8();
      ++flat;
    }
  }
  if (flat != optimizer.m().size() || flat != optimizer.v().size()) throw Error("optimizer state mismatch");
}

void write_model(FileByteWriter& writer, const Network& network, uint32_t version, uint64_t step,
                 uint32_t optimizer_present) {
  const std::vector<NamedParam> params = network.parameters();
  const std::vector<NamedBuffer> buffers = network.buffers();
  if (buffers.size() % 2 != 0) throw Error("checkpoint tensor mismatch: batch-norm buffers");

  writer.u32(kMagic);
  writer.u32(version);
  writer.u32(static_cast<uint32_t>(network.family()));
  writer.u32(network.training() ? 1u : 0u);
  writer.u64(step);
  writer.u32(optimizer_present);
  writer.u32(0);

  std::visit(
      [&](const auto& config) {
        using T = std::decay_t<decltype(config)>;
        if constexpr (std::is_same_v<T, MlpConfig>) {
          writer.i32(config.input_size);
          writer.i32(config.output_size);
          writer.u32(static_cast<uint32_t>(config.activation));
          writer.u32(static_cast<uint32_t>(config.hidden.size()));
          for (int width : config.hidden) writer.i32(width);
        } else if constexpr (std::is_same_v<T, ConvConfig>) {
          writer.i32(config.in_channels);
          writer.i32(config.in_height);
          writer.i32(config.in_width);
          writer.i32(config.pool.kernel);
          writer.i32(config.pool.stride);
          writer.u32(static_cast<uint32_t>(config.convs.size()));
          for (const ConvSpec& spec : config.convs) {
            writer.i32(spec.out_channels);
            writer.i32(spec.kernel);
            writer.i32(spec.stride);
            writer.i32(spec.pad);
          }
          writer.u32(static_cast<uint32_t>(config.fc.size()));
          for (int width : config.fc) writer.i32(width);
        } else if constexpr (std::is_same_v<T, ResNetConfig>) {
          writer.i32(config.in_channels);
          writer.i32(config.in_height);
          writer.i32(config.in_width);
          writer.i32(config.stem_channels);
          writer.i32(config.output_size);
          writer.u32(static_cast<uint32_t>(config.blocks_per_stage.size()));
          for (size_t i = 0; i < config.blocks_per_stage.size(); ++i) {
            writer.i32(config.blocks_per_stage[i]);
            writer.i32(config.stage_widths[i]);
          }
        } else if constexpr (std::is_same_v<T, ConvResNetConfig>) {
          writer.i32(config.in_channels);
          writer.i32(config.in_height);
          writer.i32(config.in_width);
          writer.i32(config.stem_channels);
          writer.i32(config.pool.kernel);
          writer.i32(config.pool.stride);
          writer.u32(static_cast<uint32_t>(config.convs.size()));
          for (const ConvSpec& spec : config.convs) {
            writer.i32(spec.out_channels);
            writer.i32(spec.kernel);
            writer.i32(spec.stride);
            writer.i32(spec.pad);
          }
          writer.u32(static_cast<uint32_t>(config.blocks_per_stage.size()));
          for (size_t i = 0; i < config.blocks_per_stage.size(); ++i) {
            writer.i32(config.blocks_per_stage[i]);
            writer.i32(config.stage_widths[i]);
          }
          writer.u32(static_cast<uint32_t>(config.fc.size()));
          for (int width : config.fc) writer.i32(width);
        } else if constexpr (std::is_same_v<T, RnnConfig>) {
          writer.i32(config.input_size);
          writer.i32(config.output_size);
          writer.u32(static_cast<uint32_t>(config.hidden.size()));
          for (int width : config.hidden) writer.i32(width);
        } else {
          static_assert(std::is_same_v<T, TransformerConfig>);
          write_transformer_config(writer, config, version);
        }
      },
      network.config());
  writer.pad8();

  write_params(writer, params);
  write_bn(writer, buffers);
}

AdamW resume_adamw(const FileByteReader& reader, const std::vector<NamedParam>& live,
                   const ParsedAdamWMeta& parsed, uint64_t step, std::vector<float>& staging,
                   Context& ctx) {
  std::vector<AdamWGroup> groups;
  groups.reserve(parsed.groups.size());
  size_t cursor = 0;
  for (const ParsedAdamGroupMeta& group : parsed.groups) {
    AdamWGroup built;
    built.weight_decay = group.weight_decay;
    built.params.reserve(group.numels.size());
    for (size_t i = 0; i < group.numels.size(); ++i) built.params.push_back(live[cursor + i]);
    cursor += group.numels.size();
    groups.push_back(std::move(built));
  }
  AdamW adamw(std::move(groups), parsed.lr, parsed.beta1, parsed.beta2, parsed.eps);
  size_t flat = 0;
  for (const ParsedAdamGroupMeta& group : parsed.groups) {
    for (size_t i = 0; i < group.numels.size(); ++i, ++flat) {
      load_tensor_from_file(reader, group.m_offsets[i], group.numels[i], adamw.m()[flat], staging, ctx);
      load_tensor_from_file(reader, group.v_offsets[i], group.numels[i], adamw.v()[flat], staging, ctx);
    }
  }
  adamw.set_step_count(step);
  return adamw;
}

struct ScopedTrainingBudget {
  Context& ctx;
  bool prev;
  ScopedTrainingBudget(Context& c, bool enable) : ctx(c), prev(c.training_budget()) {
    ctx.set_training_budget(enable);
  }
  ~ScopedTrainingBudget() { ctx.set_training_budget(prev); }
  ScopedTrainingBudget(const ScopedTrainingBudget&) = delete;
  ScopedTrainingBudget& operator=(const ScopedTrainingBudget&) = delete;
};

}  // namespace

void Network::save(const std::filesystem::path& path, const Sgd* optimizer) const {
  if (optimizer) require_owned_by(*this, optimizer->params());
  ctx_->synchronize();
  FileByteWriter writer(path);
  const uint32_t version = std::holds_alternative<TransformerConfig>(config())
                               ? transformer_file_version(std::get<TransformerConfig>(config()), false)
                               : kVersion;
  write_model(writer, *this, version, optimizer ? optimizer->step_count() : 0, optimizer ? 1u : 0u);
  if (optimizer) write_optimizer_sgd(writer, *optimizer);
  writer.commit();
}

void Network::save(const std::filesystem::path& path, const AdamW* optimizer) const {
  // Resume splits parameters() by stored group sizes, so groups must be that order.
  if (optimizer) require_owned_by(*this, flat_params(*optimizer));
  ctx_->synchronize();
  FileByteWriter writer(path);
  uint32_t version = kVersionAdamW;
  if (std::holds_alternative<TransformerConfig>(config())) {
    const TransformerConfig& transformer = std::get<TransformerConfig>(config());
    const bool kind_word = transformer_v7(transformer) ? optimizer != nullptr : true;
    version = transformer_file_version(transformer, kind_word);
  }
  write_model(writer, *this, version, optimizer ? optimizer->step_count() : 0, optimizer ? 1u : 0u);
  if (optimizer) write_optimizer_adamw(writer, *optimizer);
  writer.commit();
}

Network::Loaded Network::load(Context& ctx, const std::filesystem::path& path, LoadMode mode) {
  FileByteReader reader(path);
  const Header header = read_header(reader);
  auto config = read_config(reader, header.family, header.version);
  uint32_t param_count = 0;
  const std::vector<ParsedParamMeta> parsed_params = read_params_meta(reader, &param_count);
  const std::vector<ParsedBnMeta> parsed_bn = read_bn_meta(reader);
  std::optional<ParsedOptMeta> parsed_sgd;
  std::optional<ParsedAdamWMeta> parsed_adamw;
  if (header.optimizer_present) {
    if (header.version == kVersion || header.version == kVersionExt || header.version == kVersionBert ||
        header.version == kVersionBias) {
      parsed_sgd = read_opt_meta(reader, parsed_params);
    } else {
      const uint32_t kind = reader.u32();
      if (kind == kKindSgd) parsed_sgd = read_opt_meta(reader, parsed_params);
      else if (kind == kKindAdamW) parsed_adamw = read_adamw_meta(reader, parsed_params);
      else throw Error("unsupported optimizer kind " + std::to_string(kind));
    }
  }
  if (mode == LoadMode::Resume && !parsed_sgd && !parsed_adamw) throw Error("optimizer block missing");

  Network network = [&] {
    ScopedSkipParamInit skip_init(true);
    ScopedTrainingBudget train_budget(ctx, mode == LoadMode::Resume || ctx.training_budget());
    return std::visit(
        [&](const auto& cfg) -> Network {
          using T = std::decay_t<decltype(cfg)>;
          if constexpr (std::is_same_v<T, MlpConfig>) return build_mlp(ctx, cfg, 0);
          else if constexpr (std::is_same_v<T, ConvConfig>) return build_conv(ctx, cfg, 0);
          else if constexpr (std::is_same_v<T, ResNetConfig>) return build_resnet(ctx, cfg, 0);
          else if constexpr (std::is_same_v<T, ConvResNetConfig>) return build_conv_resnet(ctx, cfg, 0);
          else if constexpr (std::is_same_v<T, RnnConfig>) return build_rnn(ctx, cfg, 0);
          else {
            static_assert(std::is_same_v<T, TransformerConfig>);
            return build_transformer_network(ctx, cfg, 0);
          }
        },
        config);
  }();

  const std::vector<NamedParam> params = network.parameters();
  if (params.size() != parsed_params.size()) throw Error("checkpoint tensor mismatch: count");
  for (size_t i = 0; i < params.size(); ++i) require_match(parsed_params[i], params[i]);

  const std::vector<NamedBuffer> buffers = network.buffers();
  if (buffers.size() != parsed_bn.size() * 2) throw Error("checkpoint tensor mismatch: batch-norm buffers");
  for (size_t i = 0; i < parsed_bn.size(); ++i) {
    const std::string mean_prefix = strip_suffix(buffers[2 * i].name, ".running_mean");
    const std::string var_prefix = strip_suffix(buffers[2 * i + 1].name, ".running_var");
    if (mean_prefix != parsed_bn[i].prefix || var_prefix != parsed_bn[i].prefix ||
        buffers[2 * i].value->shape() != std::vector<int>{static_cast<int>(parsed_bn[i].channels)} ||
        buffers[2 * i + 1].value->shape() != std::vector<int>{static_cast<int>(parsed_bn[i].channels)}) {
      throw Error("checkpoint tensor mismatch: " + parsed_bn[i].prefix);
    }
  }

  std::vector<float> staging;
  for (size_t i = 0; i < params.size(); ++i) {
    load_tensor_from_file(reader, parsed_params[i].data_offset, parsed_params[i].numel, *params[i].value,
                          staging, ctx);
  }
  for (size_t i = 0; i < parsed_bn.size(); ++i) {
    load_tensor_from_file(reader, parsed_bn[i].mean_offset, parsed_bn[i].channels, *buffers[2 * i].value,
                          staging, ctx);
    load_tensor_from_file(reader, parsed_bn[i].var_offset, parsed_bn[i].channels,
                          *buffers[2 * i + 1].value, staging, ctx);
    *buffers[2 * i].batches = parsed_bn[i].batches;
  }
  if (header.training) network.train();
  else network.eval();

  Loaded loaded{std::move(network), std::nullopt, std::nullopt, header.step};
  if (mode == LoadMode::Resume && parsed_sgd) {
    Sgd optimizer(loaded.network.parameters(), parsed_sgd->learning_rate, parsed_sgd->momentum);
    for (size_t i = 0; i < parsed_sgd->offsets.size(); ++i) {
      load_tensor_from_file(reader, parsed_sgd->offsets[i], parsed_sgd->numels[i],
                            optimizer.velocity()[i], staging, ctx);
    }
    optimizer.set_step_count(header.step);
    loaded.optimizer = std::move(optimizer);
  } else if (mode == LoadMode::Resume && parsed_adamw) {
    loaded.adamw = resume_adamw(reader, loaded.network.parameters(), *parsed_adamw, header.step,
                                staging, ctx);
  }
  ctx.synchronize();
  return loaded;
}

void Transformer::save(const std::filesystem::path& path, const Sgd* optimizer) const {
  if (optimizer) {
    const std::vector<NamedParam> mine = parameters();
    const std::vector<NamedParam>& theirs = optimizer->params();
    if (mine.size() != theirs.size()) throw Error("optimizer does not belong to this network");
    for (size_t i = 0; i < mine.size(); ++i) {
      if (mine[i].value != theirs[i].value) throw Error("optimizer does not belong to this network");
    }
  }
  ctx_->synchronize();
  const std::vector<NamedParam> params = parameters();
  const TransformerConfig& config = std::get<TransformerConfig>(network().config());

  FileByteWriter writer(path);
  writer.u32(kMagic);
  const uint32_t version = transformer_file_version(config, optimizer != nullptr);
  writer.u32(version);
  writer.u32(static_cast<uint32_t>(network().family()));
  writer.u32(training() ? 1u : 0u);
  writer.u64(optimizer ? optimizer->step_count() : 0);
  writer.u32(optimizer ? 1u : 0u);
  writer.u32(0);
  write_transformer_config(writer, config, version);
  writer.pad8();
  write_params(writer, params);
  write_bn(writer, {});
  if (optimizer) {
    writer.u32(kKindSgd);
    write_sgd(writer, *optimizer);
  }
  writer.commit();
}

void Transformer::save(const std::filesystem::path& path, const AdamW* optimizer) const {
  // Resume splits parameters() by stored group sizes, so groups must be that order.
  if (optimizer) {
    const std::vector<NamedParam> mine = parameters();
    const std::vector<NamedParam> theirs = flat_params(*optimizer);
    if (mine.size() != theirs.size()) throw Error("optimizer does not belong to this network");
    for (size_t i = 0; i < mine.size(); ++i) {
      if (mine[i].value != theirs[i].value) throw Error("optimizer does not belong to this network");
    }
  }
  ctx_->synchronize();
  const std::vector<NamedParam> params = parameters();
  const TransformerConfig& config = std::get<TransformerConfig>(network().config());

  FileByteWriter writer(path);
  writer.u32(kMagic);
  const uint32_t version = transformer_file_version(config, transformer_v7(config) ? optimizer != nullptr : true);
  writer.u32(version);
  writer.u32(static_cast<uint32_t>(network().family()));
  writer.u32(training() ? 1u : 0u);
  writer.u64(optimizer ? optimizer->step_count() : 0);
  writer.u32(optimizer ? 1u : 0u);
  writer.u32(0);
  write_transformer_config(writer, config, version);
  writer.pad8();
  write_params(writer, params);
  write_bn(writer, {});
  if (optimizer) write_optimizer_adamw(writer, *optimizer);
  writer.commit();
}

Transformer::Loaded Transformer::load(Context& ctx, const std::filesystem::path& path, LoadMode mode) {
  FileByteReader reader(path);
  const Header header = read_header(reader, kVersionBiasAdamW);
  if (header.family != static_cast<uint32_t>(Family::Transformer)) throw Error("bad checkpoint family");
  const auto config_var = read_config(reader, header.family, header.version);
  const TransformerConfig& config = std::get<TransformerConfig>(config_var);
  uint32_t param_count = 0;
  const std::vector<ParsedParamMeta> parsed_params = read_params_meta(reader, &param_count);
  const std::vector<ParsedBnMeta> parsed_bn = read_bn_meta(reader);
  if (!parsed_bn.empty()) throw Error("checkpoint tensor mismatch: batch-norm buffers");
  std::optional<ParsedOptMeta> parsed_opt;
  std::optional<ParsedAdamWMeta> parsed_adamw;
  if (header.optimizer_present) {
    if (header.version == kVersionAdamW || header.version == kVersionExtAdamW ||
        header.version == kVersionBertAdamW || header.version == kVersionBiasAdamW) {
      const uint32_t kind = reader.u32();
      if (kind == kKindSgd) parsed_opt = read_opt_meta(reader, parsed_params);
      else if (kind == kKindAdamW) parsed_adamw = read_adamw_meta(reader, parsed_params);
      else throw Error("unsupported optimizer kind " + std::to_string(kind));
    } else {
      parsed_opt = read_opt_meta(reader, parsed_params);
    }
  }
  if (mode == LoadMode::Resume && !parsed_opt && !parsed_adamw) throw Error("optimizer block missing");

  BudgetMode budget_mode = ctx.training_budget() ? BudgetMode::TrainAdamW : BudgetMode::Inference;
  if (mode == LoadMode::Resume) {
    budget_mode = parsed_adamw ? BudgetMode::TrainAdamW : BudgetMode::TrainSgd;
  }
  const TransformerPlan plan = plan_transformer(ctx, config, budget_mode);

  Transformer model = [&] {
    ScopedSkipParamInit skip_init(true);
    return Transformer(ctx, config, 0, plan.embedding_place, plan.cuda_layers);
  }();

  const std::vector<NamedParam> params = model.parameters();
  if (params.size() != parsed_params.size()) throw Error("checkpoint tensor mismatch: count");
  for (size_t i = 0; i < params.size(); ++i) require_match(parsed_params[i], params[i]);

  std::vector<float> staging;
  for (size_t i = 0; i < params.size(); ++i) {
    load_tensor_from_file(reader, parsed_params[i].data_offset, parsed_params[i].numel, *params[i].value,
                          staging, ctx);
  }
  if (header.training) model.train();
  else model.eval();

  Loaded loaded{std::move(model), std::nullopt, header.step};
  if (mode == LoadMode::Resume && parsed_opt) {
    Sgd optimizer(loaded.model.parameters(), parsed_opt->learning_rate, parsed_opt->momentum);
    for (size_t i = 0; i < parsed_opt->offsets.size(); ++i) {
      load_tensor_from_file(reader, parsed_opt->offsets[i], parsed_opt->numels[i],
                            optimizer.velocity()[i], staging, ctx);
    }
    optimizer.set_step_count(header.step);
    loaded.optimizer = std::move(optimizer);
  } else if (mode == LoadMode::Resume && parsed_adamw) {
    loaded.adamw = resume_adamw(reader, loaded.model.parameters(), *parsed_adamw, header.step,
                                staging, ctx);
  }
  ctx.synchronize();
  return loaded;
}

}  // namespace nn
