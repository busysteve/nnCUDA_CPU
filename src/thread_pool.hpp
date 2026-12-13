#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace nn {

// Process-wide fixed thread pool for CPU parallel loops.
// Worker 0 is the calling thread; additional workers run in background threads.
// Nested or concurrent calls safely fall back to serial execution on the caller thread.
class ThreadPool {
 public:
  static ThreadPool& global();

  explicit ThreadPool(int num_threads);
  ~ThreadPool();

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int num_threads() const { return num_threads_; }

  // Invokes fn(int tid, int64_t begin, int64_t end) over [0, total) with chunks of at least min_grain.
  template <typename Fn>
  void parallel_for_tid(int64_t total, int64_t min_grain, Fn&& fn) {
    if (total <= 0) return;
    if (min_grain < 1) min_grain = 1;
    if (num_threads_ <= 1 || total <= min_grain) {
      fn(0, 0, total);
      return;
    }
    if (busy_.test_and_set(std::memory_order_acquire)) {
      fn(0, 0, total);
      return;
    }
    struct Guard {
      std::atomic_flag& flag;
      ~Guard() { flag.clear(std::memory_order_release); }
    } guard{busy_};

    const int64_t max_chunks = (total + min_grain - 1) / min_grain;
    const int64_t target_chunks =
        max_chunks < static_cast<int64_t>(num_threads_) * 4 ? max_chunks : static_cast<int64_t>(num_threads_) * 4;
    const int64_t chunk_size = (total + target_chunks - 1) / target_chunks;
    const int64_t num_chunks = (total + chunk_size - 1) / chunk_size;

    struct ContextData {
      Fn* fn;
      int64_t total;
      int64_t chunk_size;
      int64_t num_chunks;
    } data{&fn, total, chunk_size, num_chunks};

    auto trampoline = [](void* raw, int tid, int64_t chunk) {
      auto* ctx = static_cast<ContextData*>(raw);
      const int64_t begin = chunk * ctx->chunk_size;
      if (begin >= ctx->total) return;
      int64_t end = begin + ctx->chunk_size;
      if (end > ctx->total) end = ctx->total;
      (*ctx->fn)(tid, begin, end);
    };

    dispatch(&data, trampoline, num_chunks);
  }

  template <typename Fn>
  void parallel_for(int64_t total, int64_t min_grain, Fn&& fn) {
    parallel_for_tid(total, min_grain, [&](int, int64_t begin, int64_t end) { fn(begin, end); });
  }

 private:
  using TaskFn = void (*)(void*, int, int64_t);

  void dispatch(void* data, TaskFn fn, int64_t num_chunks);
  void worker_loop(int tid);
  void run_chunks(int tid);

  int num_threads_ = 1;
  std::vector<std::thread> workers_;
  std::atomic_flag busy_ = ATOMIC_FLAG_INIT;

  std::mutex mutex_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;

  void* task_data_ = nullptr;
  TaskFn task_fn_ = nullptr;
  int64_t total_chunks_ = 0;
  std::atomic<int64_t> next_chunk_{0};
  std::atomic<int> active_workers_{0};
  uint64_t generation_ = 0;
  bool stop_ = false;

  std::mutex err_mutex_;
  std::exception_ptr error_;
};

}  // namespace nn
