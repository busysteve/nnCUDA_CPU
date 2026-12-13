#pragma once

namespace nn {

bool skip_param_init();

class ScopedSkipParamInit {
 public:
  explicit ScopedSkipParamInit(bool skip = true);
  ~ScopedSkipParamInit();
  ScopedSkipParamInit(const ScopedSkipParamInit&) = delete;
  ScopedSkipParamInit& operator=(const ScopedSkipParamInit&) = delete;

 private:
  bool previous_;
};

}  // namespace nn
