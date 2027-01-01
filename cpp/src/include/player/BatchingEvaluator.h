#ifndef ROOST_PLAYER_BATCHINGEVALUATOR_H_
#define ROOST_PLAYER_BATCHINGEVALUATOR_H_

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "game/GameState.h"
#include "game/game_defs.h"
#include "player/Evaluator.h"

// Groups concurrent GameState evaluations into dense batches and runs a
// caller-provided forward callback. Safe for concurrent Evaluate calls.
class BatchingEvaluator : public Evaluator {
 public:
  using ForwardFn = std::function<void(float*, int, std::vector<Evaluation>*)>;
  // Optional leader wait callback for deterministic timeout tests. When unset,
  // slot 0 waits with condition_variable::wait_until.
  using WaitFn = std::function<bool(
      std::condition_variable&, std::unique_lock<std::mutex>&,
      std::chrono::nanoseconds, const std::function<bool()>&)>;
  // Optional follower hook for deterministic tests. Called under queue_mtx_
  // right before a follower (slot > 0) waits for batch completion.
  using FollowerWaitHook = std::function<void(int)>;

  static constexpr std::size_t kFeatureFloats =
      static_cast<std::size_t>(game::kInputChannels) *
      static_cast<std::size_t>(game::kNumBoardPoints);

  explicit BatchingEvaluator(
      ForwardFn forward_fn, int max_batch_size,
      std::chrono::nanoseconds timeout = std::chrono::milliseconds(1),
      WaitFn wait_fn = nullptr, FollowerWaitHook follower_wait_hook = nullptr)
      : forward_fn_(std::move(forward_fn)),
        max_batch_size_(max_batch_size),
        timeout_(timeout),
        wait_fn_(std::move(wait_fn)),
        follower_wait_hook_(std::move(follower_wait_hook)) {
    if (!forward_fn_) {
      throw std::invalid_argument("BatchingEvaluator forward_fn must be set");
    }
    if (max_batch_size_ <= 0) {
      throw std::invalid_argument(
          "BatchingEvaluator max_batch_size must be > 0");
    }
    if (timeout_ < std::chrono::nanoseconds::zero()) {
      throw std::invalid_argument("BatchingEvaluator timeout must be >= 0");
    }
    free_pool_.reserve(kMaxPooledBatches);
  }

  BatchingEvaluator(const BatchingEvaluator&) = delete;
  BatchingEvaluator& operator=(const BatchingEvaluator&) = delete;
  BatchingEvaluator(BatchingEvaluator&&) = delete;
  BatchingEvaluator& operator=(BatchingEvaluator&&) = delete;

  Evaluation Evaluate(const game::GameState& state) override {
    if (state.done()) {
      float terminal_value = 0.0f;
      if (state.winner() == game::Color::kBlack) {
        terminal_value = 1.0f;
      } else if (state.winner() == game::Color::kWhite) {
        terminal_value = -1.0f;
      }
      const float remaining_score =
          (state.score() - (state.get_coupon_score_diff() - state.get_komi())) /
          game::kScoreScale;
      return {{}, terminal_value, remaining_score};
    }

    std::array<float, kFeatureSize> encoded{};
    EncodeFeatures(state, encoded.data());
    return EvaluateFeatures(encoded);
  }

  std::vector<Evaluation> EvaluateFeaturesBatch(
      std::span<const float> flat_features, int count) override {
    if (count < 0 || flat_features.size() !=
                         static_cast<std::size_t>(count) * kFeatureSize) {
      throw std::invalid_argument(
          "BatchingEvaluator feature buffer size mismatch");
    }
    std::vector<Evaluation> results;
    if (count == 0) {
      return results;
    }
    results.reserve(static_cast<std::size_t>(count));
    std::vector<float> chunk_input;
    std::vector<Evaluation> chunk_outputs;
    for (int offset = 0; offset < count; offset += max_batch_size_) {
      const int chunk = std::min(max_batch_size_, count - offset);
      const std::size_t chunk_floats =
          static_cast<std::size_t>(chunk) * kFeatureSize;
      chunk_input.resize(chunk_floats);
      std::copy_n(flat_features.data() +
                      static_cast<std::size_t>(offset) * kFeatureSize,
                  chunk_floats, chunk_input.data());
      const PendingForwardGuard pending_guard(this);
      {
        const std::lock_guard<std::mutex> forward_lock(forward_mtx_);
        chunk_outputs.clear();
        forward_fn_(chunk_input.data(), chunk, &chunk_outputs);
      }
      if (chunk_outputs.size() != static_cast<std::size_t>(chunk)) {
        throw std::runtime_error("BatchingEvaluator forward_fn returned " +
                                 std::to_string(chunk_outputs.size()) +
                                 " evaluations for batch size " +
                                 std::to_string(chunk));
      }
      for (Evaluation& eval : chunk_outputs) {
        results.push_back(std::move(eval));
      }
    }
    return results;
  }

  Evaluation EvaluateFeatures(
      std::span<const float, kFeatureSize> features) override {
    std::shared_ptr<PendingBatch> batch;
    int slot = 0;
    const BatchReleaseGuard release_guard(this, &batch);
    AdoptedForwardGuard runner_guard(this);

    bool is_runner = false;
    int actual_batch_size = 0;

    {
      std::unique_lock<std::mutex> lock(queue_mtx_);
      if (active_batch_ == nullptr) {
        active_batch_ = AcquireBatchLocked();
      }
      batch = active_batch_;
      slot = batch->count;
      std::copy_n(
          features.data(), kFeatureSize,
          batch->input.data() + static_cast<std::size_t>(slot) * kFeatureSize);
      ++batch->count;

      if (batch->count == max_batch_size_) {
        DetachBatchLocked(batch);
        ++forwards_pending_;
        runner_guard.Adopt(batch.get());
        is_runner = true;
        actual_batch_size = batch->count;
      } else if (slot == 0) {
        // Only slot 0 runs the timed wait. Followers wait on completion to
        // stop timeout wakeup herds.
        if (timeout_ > std::chrono::nanoseconds::zero()) {
          if (wait_fn_) {
            try {
              wait_fn_(batch->cv, lock, timeout_,
                       [&batch] { return batch->detached; });
            } catch (...) {
              if (!lock.owns_lock()) {
                lock.lock();
              }
              if (!batch->detached) {
                DetachBatchLocked(batch);
                batch->error = CaptureCurrentException();
                batch->completed = true;
                batch->cv.notify_all();
              }
              throw;
            }
          } else {
            const std::chrono::steady_clock::time_point now =
                std::chrono::steady_clock::now();
            const std::chrono::steady_clock::duration max_wait =
                std::chrono::steady_clock::time_point::max() - now;
            const std::chrono::steady_clock::duration wait_duration =
                std::min<std::chrono::steady_clock::duration>(timeout_,
                                                              max_wait);
            batch->cv.wait_until(lock, now + wait_duration,
                                 [&batch] { return batch->detached; });
          }
        }
        // Keep collecting arrivals into this partial batch while a forward pass
        // is in flight: detaching early only queues a small batch behind
        // forward_mtx_ and fragments subsequent waves.
        if (!batch->detached && forwards_pending_ > 0) {
          batch->cv.wait(lock, [this, &batch] {
            return batch->detached || forwards_pending_ == 0;
          });
        }
        if (!batch->detached) {
          DetachBatchLocked(batch);
          ++forwards_pending_;
          runner_guard.Adopt(batch.get());
          is_runner = true;
          actual_batch_size = batch->count;
        } else {
          batch->cv.wait(lock, [&batch] { return batch->completed; });
        }
      } else {
        if (follower_wait_hook_) {
          follower_wait_hook_(slot);
        }
        batch->cv.wait(lock, [&batch] { return batch->completed; });
      }
    }

    if (is_runner) {
      CapturedError batch_error;
      {
        const std::lock_guard<std::mutex> forward_lock(forward_mtx_);
        try {
          batch->outputs.clear();
          forward_fn_(batch->input.data(), actual_batch_size, &batch->outputs);
          if (batch->outputs.size() !=
              static_cast<std::size_t>(actual_batch_size)) {
            throw std::runtime_error("BatchingEvaluator forward_fn returned " +
                                     std::to_string(batch->outputs.size()) +
                                     " evaluations for batch size " +
                                     std::to_string(actual_batch_size));
          }
        } catch (...) {
          batch_error = CaptureCurrentException();
        }
      }

      const std::lock_guard<std::mutex> lock(queue_mtx_);
      batch->error = std::move(batch_error);
      batch->completed = true;
      batch->cv.notify_all();
      DecrementPendingForwardLocked();
      runner_guard.Release();
    }

    if (batch->error.kind != ErrorKind::kNone) {
      ThrowCapturedError(batch->error);
    }
    return std::move(batch->outputs[static_cast<std::size_t>(slot)]);
  }

 private:
  static constexpr std::size_t kMaxPooledBatches = 8;
  static constexpr const char* kFallbackErrorMessage =
      "BatchingEvaluator forward callback failed";

  enum class ErrorKind {
    kNone,
    kRuntimeError,
    kInvalidArgument,
    kOutOfRange,
    kLogicError,
    kOtherStdException,
    kUnknown,
  };

  struct CapturedError {
    ErrorKind kind = ErrorKind::kNone;
    std::string message;
  };

  static CapturedError MakeCapturedError(const ErrorKind kind,
                                         const char* const what) noexcept {
    try {
      return {kind, what != nullptr ? std::string(what) : std::string()};
    } catch (...) {
      return {kind, {}};
    }
  }

  // Copies exception type and message so each waiting thread throws its own
  // exception object instead of sharing one std::exception_ptr across threads.
  // Leaves message empty if allocation fails; ThrowCapturedError supplies a
  // fixed fallback message.
  static CapturedError CaptureCurrentException() noexcept {
    try {
      throw;
    } catch (const std::invalid_argument& err) {
      return MakeCapturedError(ErrorKind::kInvalidArgument, err.what());
    } catch (const std::out_of_range& err) {
      return MakeCapturedError(ErrorKind::kOutOfRange, err.what());
    } catch (const std::logic_error& err) {
      return MakeCapturedError(ErrorKind::kLogicError, err.what());
    } catch (const std::runtime_error& err) {
      return MakeCapturedError(ErrorKind::kRuntimeError, err.what());
    } catch (const std::exception& err) {
      return MakeCapturedError(ErrorKind::kOtherStdException, err.what());
    } catch (...) {
      return {ErrorKind::kUnknown, {}};
    }
  }

  [[noreturn]] static void ThrowCapturedError(const CapturedError& error) {
    const char* const message =
        error.message.empty() ? kFallbackErrorMessage : error.message.c_str();
    switch (error.kind) {
      case ErrorKind::kInvalidArgument:
        throw std::invalid_argument(message);
      case ErrorKind::kOutOfRange:
        throw std::out_of_range(message);
      case ErrorKind::kLogicError:
        throw std::logic_error(message);
      case ErrorKind::kRuntimeError:
      case ErrorKind::kOtherStdException:
      case ErrorKind::kUnknown:
      case ErrorKind::kNone:
        throw std::runtime_error(message);
    }
    throw std::runtime_error(message);
  }

  struct PendingBatch {
    explicit PendingBatch(int max_batch_size)
        : input(static_cast<std::size_t>(max_batch_size) * kFeatureFloats,
                0.0f) {
      outputs.reserve(static_cast<std::size_t>(max_batch_size));
    }

    void Reset() {
      count = 0;
      finished_threads = 0;
      detached = false;
      completed = false;
      outputs.clear();
      error = {};
    }

    std::vector<float> input;
    std::vector<Evaluation> outputs;
    CapturedError error;
    std::condition_variable cv;
    int count = 0;
    int finished_threads = 0;
    bool detached = false;
    bool completed = false;
  };

  class PendingForwardGuard {
   public:
    explicit PendingForwardGuard(BatchingEvaluator* owner) : owner_(owner) {
      const std::lock_guard<std::mutex> lock(owner_->queue_mtx_);
      ++owner_->forwards_pending_;
    }
    PendingForwardGuard(const PendingForwardGuard&) = delete;
    PendingForwardGuard& operator=(const PendingForwardGuard&) = delete;
    PendingForwardGuard(PendingForwardGuard&&) = delete;
    PendingForwardGuard& operator=(PendingForwardGuard&&) = delete;

    ~PendingForwardGuard() {
      const std::lock_guard<std::mutex> lock(owner_->queue_mtx_);
      owner_->DecrementPendingForwardLocked();
    }

   private:
    BatchingEvaluator* owner_ = nullptr;
  };

  // Adopts an already-incremented forwards_pending_ count without locking on
  // construction, and completes the batch with kUnknown on early unwind. Call
  // Adopt() as the last step under queue_mtx_; the destructor locks queue_mtx_.
  class AdoptedForwardGuard {
   public:
    explicit AdoptedForwardGuard(BatchingEvaluator* owner) noexcept
        : owner_(owner) {}
    AdoptedForwardGuard(const AdoptedForwardGuard&) = delete;
    AdoptedForwardGuard& operator=(const AdoptedForwardGuard&) = delete;
    AdoptedForwardGuard(AdoptedForwardGuard&&) = delete;
    AdoptedForwardGuard& operator=(AdoptedForwardGuard&&) = delete;

    void Adopt(PendingBatch* batch) noexcept { batch_ = batch; }

    void Release() noexcept { batch_ = nullptr; }

    ~AdoptedForwardGuard() {
      if (owner_ == nullptr || batch_ == nullptr) {
        return;
      }
      const std::lock_guard<std::mutex> lock(owner_->queue_mtx_);
      batch_->error = {ErrorKind::kUnknown, {}};
      batch_->completed = true;
      batch_->cv.notify_all();
      owner_->DecrementPendingForwardLocked();
    }

   private:
    BatchingEvaluator* owner_ = nullptr;
    PendingBatch* batch_ = nullptr;
  };

  class BatchReleaseGuard {
   public:
    explicit BatchReleaseGuard(BatchingEvaluator* owner,
                               std::shared_ptr<PendingBatch>* batch_ptr)
        : owner_(owner), batch_ptr_(batch_ptr) {}
    BatchReleaseGuard(const BatchReleaseGuard&) = delete;
    BatchReleaseGuard& operator=(const BatchReleaseGuard&) = delete;
    BatchReleaseGuard(BatchReleaseGuard&&) = delete;
    BatchReleaseGuard& operator=(BatchReleaseGuard&&) = delete;

    ~BatchReleaseGuard() {
      if (owner_ == nullptr || batch_ptr_ == nullptr ||
          *batch_ptr_ == nullptr) {
        return;
      }
      std::shared_ptr<PendingBatch>& target = *batch_ptr_;
      const std::lock_guard<std::mutex> guard_lock(owner_->queue_mtx_);
      if (target->detached && ++target->finished_threads == target->count) {
        if (owner_->free_pool_.size() < kMaxPooledBatches) {
          target->Reset();
          owner_->free_pool_.push_back(std::move(target));
        }
      }
    }

   private:
    BatchingEvaluator* owner_ = nullptr;
    std::shared_ptr<PendingBatch>* batch_ptr_ = nullptr;
  };

  // Caller must hold queue_mtx_.
  std::shared_ptr<PendingBatch> AcquireBatchLocked() {
    if (!free_pool_.empty()) {
      std::shared_ptr<PendingBatch> reused = std::move(free_pool_.back());
      free_pool_.pop_back();
      return reused;
    }
    return std::make_shared<PendingBatch>(max_batch_size_);
  }

  // Caller must hold queue_mtx_.
  void DetachBatchLocked(const std::shared_ptr<PendingBatch>& batch) noexcept {
    batch->detached = true;
    if (active_batch_ == batch) {
      active_batch_.reset();
    }
  }

  // Caller must hold queue_mtx_.
  void DecrementPendingForwardLocked() noexcept {
    if (--forwards_pending_ == 0 && active_batch_ != nullptr) {
      active_batch_->cv.notify_all();
    }
  }

  ForwardFn forward_fn_;
  int max_batch_size_;
  std::chrono::nanoseconds timeout_;
  WaitFn wait_fn_;
  FollowerWaitHook follower_wait_hook_;

  // queue_mtx_ and forward_mtx_ never nest. For a batch that a caller has,
  // batch->detached is false only when active_batch_ == batch (pooled batches
  // reset detached to false). A partial EvaluateFeatures batch waits with no
  // bound while EvaluateFeaturesBatch calls overlap continuously.
  std::mutex queue_mtx_;
  std::mutex forward_mtx_;
  std::shared_ptr<PendingBatch> active_batch_;
  std::vector<std::shared_ptr<PendingBatch>> free_pool_;
  int forwards_pending_ = 0;
};

#endif  // ROOST_PLAYER_BATCHINGEVALUATOR_H_
