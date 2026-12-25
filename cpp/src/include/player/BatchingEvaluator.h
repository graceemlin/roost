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
  // Optional wait callback for deterministic timeout tests. When unset,
  // Evaluate waits with condition_variable::wait_until.
  using WaitFn = std::function<bool(
      std::condition_variable&, std::unique_lock<std::mutex>&,
      std::chrono::nanoseconds, const std::function<bool()>&)>;

  static constexpr std::size_t kFeatureFloats =
      static_cast<std::size_t>(game::kInputChannels) *
      static_cast<std::size_t>(game::kNumBoardPoints);

  explicit BatchingEvaluator(
      ForwardFn forward_fn, int max_batch_size,
      std::chrono::nanoseconds timeout = std::chrono::milliseconds(1),
      WaitFn wait_fn = nullptr)
      : forward_fn_(std::move(forward_fn)),
        max_batch_size_(max_batch_size),
        timeout_(timeout),
        wait_fn_(std::move(wait_fn)) {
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

    std::array<float, kFeatureFloats> encoded{};
    EncodeFeatures(state, encoded.data());

    std::shared_ptr<PendingBatch> batch;
    int slot = 0;
    const BatchReleaseGuard release_guard(this, &batch);

    bool is_runner = false;
    int actual_batch_size = 0;

    {
      std::unique_lock<std::mutex> lock(queue_mtx_);
      if (active_batch_ == nullptr) {
        active_batch_ = AcquireBatchLocked();
      }
      batch = active_batch_;
      slot = batch->count;
      std::copy_n(encoded.data(), kFeatureFloats,
                  batch->input.data() +
                      static_cast<std::size_t>(slot) * kFeatureFloats);
      ++batch->count;

      if (batch->count == max_batch_size_) {
        DetachBatchLocked(batch);
        is_runner = true;
        actual_batch_size = batch->count;
      } else {
        if (timeout_ > std::chrono::nanoseconds::zero()) {
          if (wait_fn_) {
            wait_fn_(batch->cv, lock, timeout_,
                     [&batch] { return batch->detached; });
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
        if (!batch->detached) {
          DetachBatchLocked(batch);
          is_runner = true;
          actual_batch_size = batch->count;
        } else {
          batch->cv.wait(lock, [&batch] { return batch->completed; });
        }
      }
    }

    if (is_runner) {
      std::exception_ptr batch_error;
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
          batch_error = std::current_exception();
        }
      }

      const std::lock_guard<std::mutex> lock(queue_mtx_);
      batch->error = batch_error;
      batch->completed = true;
      batch->cv.notify_all();
    }

    if (batch->error != nullptr) {
      std::rethrow_exception(batch->error);
    }
    return std::move(batch->outputs[static_cast<std::size_t>(slot)]);
  }

 private:
  static constexpr std::size_t kMaxPooledBatches = 8;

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
      error = nullptr;
    }

    std::vector<float> input;
    std::vector<Evaluation> outputs;
    std::exception_ptr error;
    std::condition_variable cv;
    int count = 0;
    int finished_threads = 0;
    bool detached = false;
    bool completed = false;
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
  void DetachBatchLocked(const std::shared_ptr<PendingBatch>& batch) {
    batch->detached = true;
    if (active_batch_ == batch) {
      active_batch_.reset();
    }
  }

  ForwardFn forward_fn_;
  int max_batch_size_;
  std::chrono::nanoseconds timeout_;
  WaitFn wait_fn_;

  std::mutex queue_mtx_;
  std::mutex forward_mtx_;
  std::shared_ptr<PendingBatch> active_batch_;
  std::vector<std::shared_ptr<PendingBatch>> free_pool_;
};

#endif  // ROOST_PLAYER_BATCHINGEVALUATOR_H_
