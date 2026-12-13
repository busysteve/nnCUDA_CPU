#include "thread_pool.hpp"

#include <algorithm>
#include <cstdlib>

namespace nn {
namespace {

int detect_thread_count() {
  if (const char* env = std::getenv("NN_NUM_THREADS")) {
    char* end = nullptr;
    const long val = std::strtol(env, &end, 10);
    if (end != env && *end == '\0' && val >= 1 && val <= 1024) {
      return static_cast<int>(val);
    }
  }
  const unsigned int hw = std::thread::hardware_concurrency();
  return hw > 0 ? static_cast<int>(hw) : 1;
}

}  // namespace

ThreadPool& ThreadPool::global() {
  static ThreadPool pool(detect_thread_count());
  return pool;
}

ThreadPool::ThreadPool(int num_threads) : num_threads_(std::max(1, num_threads)) {
  workers_.reserve(static_cast<size_t>(num_threads_ - 1));
  for (int tid = 1; tid < num_threads_; ++tid) {
    workers_.emplace_back(&ThreadPool::worker_loop, this, tid);
  }
}

ThreadPool::~ThreadPool() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
    ++generation_;
  }
  cv_work_.notify_all();
  for (std::thread& worker : workers_) {
    if (worker.joinable()) worker.join();
  }
}

void ThreadPool::run_chunks(int tid) {
  while (true) {
    const int64_t chunk = next_chunk_.fetch_add(1, std::memory_order_relaxed);
    if (chunk >= total_chunks_) break;
    try {
      task_fn_(task_data_, tid, chunk);
    } catch (...) {
      std::lock_guard<std::mutex> lock(err_mutex_);
      if (!error_) error_ = std::current_exception();
    }
  }
}

void ThreadPool::worker_loop(int tid) {
  uint64_t seen = 0;
  while (true) {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_work_.wait(lock, [&]() { return generation_ != seen || stop_; });
      if (stop_) return;
      seen = generation_;
    }
    run_chunks(tid);
    if (active_workers_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      std::lock_guard<std::mutex> lock(mutex_);
      cv_done_.notify_one();
    }
  }
}

void ThreadPool::dispatch(void* data, TaskFn fn, int64_t num_chunks) {
  const int bg_workers = static_cast<int>(workers_.size());
  error_ = nullptr;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    task_data_ = data;
    task_fn_ = fn;
    total_chunks_ = num_chunks;
    next_chunk_.store(0, std::memory_order_relaxed);
    active_workers_.store(bg_workers, std::memory_order_release);
    ++generation_;
  }
  cv_work_.notify_all();

  run_chunks(0);

  if (active_workers_.load(std::memory_order_acquire) > 0) {
    // Brief spin before sleeping to avoid futex latency on short kernels.
    for (int spin = 0; spin < 200; ++spin) {
      if (active_workers_.load(std::memory_order_acquire) == 0) break;
      std::this_thread::yield();
    }
    if (active_workers_.load(std::memory_order_acquire) > 0) {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_done_.wait(lock, [&]() { return active_workers_.load(std::memory_order_acquire) == 0; });
    }
  }

  if (error_) {
    std::exception_ptr err = error_;
    error_ = nullptr;
    std::rethrow_exception(err);
  }
}

}  // namespace nn
