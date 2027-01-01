#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <future>
#include <latch>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "game/Action.h"
#include "game/GameState.h"
#include "game/game_defs.h"
#include "player/BatchingEvaluator.h"
#include "player/Evaluator.h"

namespace {

constexpr std::size_t kArea = static_cast<std::size_t>(game::kNumBoardPoints);
constexpr std::chrono::seconds kWaitTimeout(30);

// Builds a non-terminal state with one Black stone at point_idx (White to
// move), so channel 1 has a unique 1.0f marker at point_idx.
game::GameState MakeTaggedState(int point_idx) {
  game::GameState state(7.5f);
  const int row = point_idx / game::kBoardSize;
  const int col = point_idx % game::kBoardSize;
  state.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, row, col));
  return state;
}

// Extracts the unique Black stone index from channel 1 of one feature slot.
// Returns std::nullopt if the slot does not match MakeTaggedState.
std::optional<int> DecodeTagFromSlot(const float* slot_data) {
  std::optional<int> found;
  for (std::size_t i = 0; i < kArea; ++i) {
    if (slot_data[kArea + i] > 0.5f) {
      if (found.has_value()) {
        return std::nullopt;
      }
      found = static_cast<int>(i);
    }
  }
  return found;
}

Evaluator::Evaluation ExpectedEvaluationForTag(int tag) {
  std::vector<float> policy(static_cast<std::size_t>(game::kNumActions), 0.0f);
  policy[static_cast<std::size_t>(tag)] = 1.0f;
  const float value =
      static_cast<float>(tag) / static_cast<float>(game::kNumBoardPoints);
  const float score_mean = static_cast<float>(tag) * 0.1f;
  return {std::move(policy), value, score_mean};
}

void FillTaggedOutputs(const float* input, int batch_size,
                       std::vector<Evaluator::Evaluation>* outputs) {
  for (int s = 0; s < batch_size; ++s) {
    const float* slot_ptr =
        input + static_cast<std::size_t>(s) * BatchingEvaluator::kFeatureFloats;
    const std::optional<int> tag = DecodeTagFromSlot(slot_ptr);
    if (!tag.has_value()) {
      throw std::runtime_error("Unexpected feature encoding in batch slot");
    }
    outputs->push_back(ExpectedEvaluationForTag(*tag));
  }
}

testing::AssertionResult EvaluationMatchesTag(const Evaluator::Evaluation& eval,
                                              int tag) {
  const Evaluator::Evaluation expected = ExpectedEvaluationForTag(tag);
  if (eval.policy.size() != expected.policy.size()) {
    return testing::AssertionFailure()
           << "policy size mismatch for tag " << tag << ": got "
           << eval.policy.size() << ", expected " << expected.policy.size();
  }
  const float actual_prob = eval.policy[static_cast<std::size_t>(tag)];
  if (actual_prob != 1.0f) {
    return testing::AssertionFailure() << "policy[" << tag << "] mismatch: got "
                                       << actual_prob << ", expected 1.0";
  }
  if (eval.value != expected.value) {
    return testing::AssertionFailure()
           << "value mismatch for tag " << tag << ": got " << eval.value
           << ", expected " << expected.value;
  }
  if (eval.score_mean != expected.score_mean) {
    return testing::AssertionFailure()
           << "score_mean mismatch for tag " << tag << ": got "
           << eval.score_mean << ", expected " << expected.score_mean;
  }
  return testing::AssertionSuccess();
}

class ScopedThread {
 public:
  ScopedThread() = default;
  ScopedThread(const ScopedThread&) = delete;
  ScopedThread& operator=(const ScopedThread&) = delete;
  ScopedThread(ScopedThread&&) = delete;
  ScopedThread& operator=(ScopedThread&&) = delete;
  ~ScopedThread() { Join(); }

  void Reset(std::thread thread) {
    Join();
    thread_ = std::move(thread);
  }

  void Join() {
    if (thread_.joinable()) {
      thread_.join();
    }
  }

 private:
  std::thread thread_;
};

class ScopedSignal {
 public:
  explicit ScopedSignal(std::promise<void>* promise) noexcept
      : promise_(promise) {}
  ScopedSignal(const ScopedSignal&) = delete;
  ScopedSignal& operator=(const ScopedSignal&) = delete;
  ScopedSignal(ScopedSignal&&) = delete;
  ScopedSignal& operator=(ScopedSignal&&) = delete;
  ~ScopedSignal() { Signal(); }

  void Signal() noexcept {
    if (promise_ == nullptr) {
      return;
    }
    try {
      promise_->set_value();
    } catch (const std::future_error&) {
    }
    promise_ = nullptr;
  }

 private:
  std::promise<void>* promise_ = nullptr;
};

TEST(BatchingEvaluatorTest, InvalidConstructorArgsThrow) {
  const BatchingEvaluator::ForwardFn valid_fn =
      [](float* input, int batch_size,
         std::vector<Evaluator::Evaluation>* outputs) {
        FillTaggedOutputs(input, batch_size, outputs);
      };

  EXPECT_THROW((void)BatchingEvaluator(BatchingEvaluator::ForwardFn{}, 4,
                                       std::chrono::milliseconds(1)),
               std::invalid_argument);
  EXPECT_THROW(
      (void)BatchingEvaluator(nullptr, 4, std::chrono::milliseconds(1)),
      std::invalid_argument);
  EXPECT_THROW(
      (void)BatchingEvaluator(valid_fn, 0, std::chrono::milliseconds(1)),
      std::invalid_argument);
  EXPECT_THROW(
      (void)BatchingEvaluator(valid_fn, -3, std::chrono::milliseconds(1)),
      std::invalid_argument);
  EXPECT_THROW(
      (void)BatchingEvaluator(valid_fn, 4, std::chrono::milliseconds(-1)),
      std::invalid_argument);
  EXPECT_THROW(
      (void)BatchingEvaluator(valid_fn, 4, std::chrono::nanoseconds(-1)),
      std::invalid_argument);

  EXPECT_NO_THROW(
      (void)BatchingEvaluator(valid_fn, 1, std::chrono::milliseconds(0)));
  EXPECT_NO_THROW((void)BatchingEvaluator(
      valid_fn, 4, std::chrono::milliseconds(1), nullptr));
}

TEST(BatchingEvaluatorTest, TerminalStateSkipsForwardAndReturnsExactValue) {
  std::atomic<bool> forward_called{false};
  BatchingEvaluator eval(
      [&forward_called](float* /*input*/, int /*batch_size*/,
                        std::vector<Evaluator::Evaluation>* /*outputs*/) {
        forward_called.store(true);
        throw std::runtime_error("forward_fn must not run on terminal states");
      },
      /*max_batch_size=*/4, std::chrono::hours(1));

  // White wins on an empty board because komi is positive.
  game::GameState white_win(7.5f);
  white_win.move(game::Action(game::Color::kBlack, game::ActionType::kPass));
  white_win.move(game::Action(game::Color::kWhite, game::ActionType::kPass));
  ASSERT_TRUE(white_win.done());
  const Evaluator::Evaluation white_eval = eval.Evaluate(white_win);
  EXPECT_TRUE(white_eval.policy.empty());
  EXPECT_FLOAT_EQ(white_eval.value, -1.0f);
  EXPECT_FLOAT_EQ(white_eval.score_mean, 0.0f);

  // Draw on an empty board with zero komi.
  game::GameState draw_state(0.0f);
  draw_state.move(game::Action(game::Color::kBlack, game::ActionType::kPass));
  draw_state.move(game::Action(game::Color::kWhite, game::ActionType::kPass));
  ASSERT_TRUE(draw_state.done());
  const Evaluator::Evaluation draw_eval = eval.Evaluate(draw_state);
  EXPECT_TRUE(draw_eval.policy.empty());
  EXPECT_FLOAT_EQ(draw_eval.value, 0.0f);
  EXPECT_FLOAT_EQ(draw_eval.score_mean, 0.0f);

  // Black wins with both board area and coupon score diff.
  game::GameState black_win(/*komi=*/5.0f,
                            game::CouponConfig{/*top_coupon=*/4.0f,
                                               /*coupon_step=*/1.0f,
                                               /*num_coupons=*/1});
  black_win.move(game::Action(game::Color::kBlack, game::ActionType::kCoupon));
  black_win.move(game::Action(game::Color::kWhite, game::ActionType::kPass));
  black_win.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 0));
  black_win.move(game::Action(game::Color::kWhite, game::ActionType::kPass));
  black_win.move(game::Action(game::Color::kBlack, game::ActionType::kPass));
  ASSERT_TRUE(black_win.done());
  ASSERT_EQ(black_win.winner(), game::Color::kBlack);
  const float expected_remaining =
      (black_win.score() -
       (black_win.get_coupon_score_diff() - black_win.get_komi())) /
      game::kScoreScale;
  const Evaluator::Evaluation black_eval = eval.Evaluate(black_win);
  EXPECT_TRUE(black_eval.policy.empty());
  EXPECT_FLOAT_EQ(black_eval.value, 1.0f);
  EXPECT_FLOAT_EQ(black_eval.score_mean, expected_remaining);

  EXPECT_FALSE(forward_called.load());
}

TEST(BatchingEvaluatorTest, ExactFullBatchTrigger) {
  constexpr int kBatchSize = 4;
  std::vector<int> observed_sizes;
  std::atomic<int> forward_calls{0};

  BatchingEvaluator eval(
      [&forward_calls, &observed_sizes](
          float* input, int batch_size,
          std::vector<Evaluator::Evaluation>* outputs) {
        forward_calls.fetch_add(1);
        observed_sizes.push_back(batch_size);
        FillTaggedOutputs(input, batch_size, outputs);
      },
      kBatchSize, std::chrono::hours(1));

  std::vector<Evaluator::Evaluation> results(
      static_cast<std::size_t>(kBatchSize), Evaluator::Evaluation({}, 0.0f));
  std::array<std::thread, static_cast<std::size_t>(kBatchSize)> workers;
  for (int i = 0; i < kBatchSize; ++i) {
    workers[static_cast<std::size_t>(i)] = std::thread([&eval, &results, i] {
      results[static_cast<std::size_t>(i)] = eval.Evaluate(MakeTaggedState(i));
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }

  EXPECT_EQ(forward_calls.load(), 1);
  ASSERT_EQ(observed_sizes.size(), 1U);
  EXPECT_EQ(observed_sizes[0], kBatchSize);
  for (int i = 0; i < kBatchSize; ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(EvaluationMatchesTag(results[static_cast<std::size_t>(i)], i));
  }

  // Batch size 1 runs immediately on a single thread.
  int single_calls = 0;
  int single_batch_size = 0;
  BatchingEvaluator single_eval(
      [&single_calls, &single_batch_size](
          float* input, int batch_size,
          std::vector<Evaluator::Evaluation>* outputs) {
        ++single_calls;
        single_batch_size = batch_size;
        FillTaggedOutputs(input, batch_size, outputs);
      },
      /*max_batch_size=*/1, std::chrono::hours(1));
  const Evaluator::Evaluation single_res =
      single_eval.Evaluate(MakeTaggedState(40));
  EXPECT_EQ(single_calls, 1);
  EXPECT_EQ(single_batch_size, 1);
  EXPECT_TRUE(EvaluationMatchesTag(single_res, 40));
}

TEST(BatchingEvaluatorTest, PartialBatchTimeoutOnlyLeaderWaitsWithTimeout) {
  constexpr int kMaxBatchSize = 4;
  constexpr int kNumThreads = 3;
  constexpr std::chrono::milliseconds kTimeout(60);
  std::atomic<int> forward_calls{0};
  std::vector<int> observed_sizes;

  std::mutex wait_mtx;
  std::condition_variable wait_cv;
  int wait_calls = 0;
  int followers_waiting = 0;
  std::chrono::nanoseconds observed_timeout = std::chrono::nanoseconds::zero();

  // Only slot 0 enters wait_fn; followers wait on completion with no timer.
  BatchingEvaluator eval(
      [&forward_calls, &observed_sizes](
          float* input, int batch_size,
          std::vector<Evaluator::Evaluation>* outputs) {
        forward_calls.fetch_add(1);
        observed_sizes.push_back(batch_size);
        FillTaggedOutputs(input, batch_size, outputs);
      },
      kMaxBatchSize, kTimeout,
      [&wait_mtx, &wait_cv, &wait_calls, &followers_waiting, &observed_timeout](
          std::condition_variable& /*cv*/, std::unique_lock<std::mutex>& lock,
          std::chrono::nanoseconds timeout, const std::function<bool()>& pred) {
        lock.unlock();
        {
          std::unique_lock<std::mutex> wait_lock(wait_mtx);
          observed_timeout = timeout;
          ++wait_calls;
          wait_cv.wait(wait_lock, [&followers_waiting] {
            return followers_waiting == kNumThreads - 1;
          });
        }
        lock.lock();
        return pred();
      },
      [&wait_mtx, &wait_cv, &followers_waiting](int slot) {
        EXPECT_GT(slot, 0);
        {
          const std::lock_guard<std::mutex> wait_lock(wait_mtx);
          ++followers_waiting;
        }
        wait_cv.notify_all();
      });

  std::vector<Evaluator::Evaluation> results(
      static_cast<std::size_t>(kNumThreads), Evaluator::Evaluation({}, 0.0f));
  std::array<std::thread, static_cast<std::size_t>(kNumThreads)> workers;
  for (int i = 0; i < kNumThreads; ++i) {
    workers[static_cast<std::size_t>(i)] = std::thread([&eval, &results, i] {
      results[static_cast<std::size_t>(i)] =
          eval.Evaluate(MakeTaggedState(10 + i));
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }

  EXPECT_EQ(observed_timeout, kTimeout);
  EXPECT_EQ(wait_calls, 1);
  EXPECT_EQ(followers_waiting, kNumThreads - 1);
  EXPECT_EQ(forward_calls.load(), 1);
  ASSERT_EQ(observed_sizes.size(), 1U);
  EXPECT_EQ(observed_sizes[0], kNumThreads);
  for (int i = 0; i < kNumThreads; ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(
        EvaluationMatchesTag(results[static_cast<std::size_t>(i)], 10 + i));
  }

  // Zero timeout detaches and evaluates immediately on a single thread.
  int zero_timeout_calls = 0;
  int zero_timeout_batch_size = 0;
  BatchingEvaluator zero_timeout_eval(
      [&zero_timeout_calls, &zero_timeout_batch_size](
          float* input, int batch_size,
          std::vector<Evaluator::Evaluation>* outputs) {
        ++zero_timeout_calls;
        zero_timeout_batch_size = batch_size;
        FillTaggedOutputs(input, batch_size, outputs);
      },
      /*max_batch_size=*/4, std::chrono::milliseconds(0));
  const Evaluator::Evaluation immediate =
      zero_timeout_eval.Evaluate(MakeTaggedState(7));
  EXPECT_EQ(zero_timeout_calls, 1);
  EXPECT_EQ(zero_timeout_batch_size, 1);
  EXPECT_TRUE(EvaluationMatchesTag(immediate, 7));
}

TEST(BatchingEvaluatorTest, ImmediateDetachmentOverlappingNextBatch) {
  // Part A: Full batches overlap while batch 1 pauses in forward_fn, and
  // forward_fn stays serialized under forward_mtx_.
  {
    constexpr int kBatchSize = 2;
    constexpr int kTotalWorkers = 6;
    std::atomic<int> call_count{0};
    std::atomic<int> active_forwards{0};
    std::atomic<int> max_active_forwards{0};
    std::vector<int> observed_sizes;
    std::promise<void> call1_entered;
    std::promise<void> allow_call1_finish;
    const std::shared_future<void> release_call1 =
        allow_call1_finish.get_future().share();

    BatchingEvaluator eval(
        [&call_count, &active_forwards, &max_active_forwards, &observed_sizes,
         &call1_entered,
         &release_call1](float* input, int batch_size,
                         std::vector<Evaluator::Evaluation>* outputs) {
          const int cur = active_forwards.fetch_add(1) + 1;
          int prev_max = max_active_forwards.load();
          while (cur > prev_max &&
                 !max_active_forwards.compare_exchange_weak(prev_max, cur)) {
          }
          const int idx = call_count.fetch_add(1);
          observed_sizes.push_back(batch_size);
          if (idx == 0) {
            call1_entered.set_value();
            release_call1.wait();
          }
          FillTaggedOutputs(input, batch_size, outputs);
          active_forwards.fetch_sub(1);
        },
        kBatchSize, std::chrono::hours(1));

    std::vector<Evaluator::Evaluation> results(
        static_cast<std::size_t>(kTotalWorkers),
        Evaluator::Evaluation({}, 0.0f));
    std::array<std::thread, static_cast<std::size_t>(kTotalWorkers)> workers;
    for (int i = 0; i < 2; ++i) {
      workers[static_cast<std::size_t>(i)] = std::thread([&eval, &results, i] {
        results[static_cast<std::size_t>(i)] =
            eval.Evaluate(MakeTaggedState(20 + i));
      });
    }

    call1_entered.get_future().wait();

    // Launch batches 2 and 3 while batch 1 pauses inside forward_fn.
    std::latch overlap_ready(4);
    for (int i = 2; i < kTotalWorkers; ++i) {
      workers[static_cast<std::size_t>(i)] =
          std::thread([&eval, &results, &overlap_ready, i] {
            const game::GameState state = MakeTaggedState(20 + i);
            overlap_ready.arrive_and_wait();
            results[static_cast<std::size_t>(i)] = eval.Evaluate(state);
          });
    }
    overlap_ready.wait();
    allow_call1_finish.set_value();

    for (std::thread& worker : workers) {
      worker.join();
    }

    EXPECT_EQ(call_count.load(), 3);
    EXPECT_EQ(max_active_forwards.load(), 1);
    ASSERT_EQ(observed_sizes.size(), 3U);
    for (std::size_t i = 0; i < observed_sizes.size(); ++i) {
      SCOPED_TRACE(i);
      EXPECT_EQ(observed_sizes[i], kBatchSize);
    }
    for (int i = 0; i < kTotalWorkers; ++i) {
      SCOPED_TRACE(i);
      EXPECT_TRUE(
          EvaluationMatchesTag(results[static_cast<std::size_t>(i)], 20 + i));
    }
  }

  // Part B: A timed-out partial batch detaches immediately, so new threads
  // that arrive during forward_fn form an independent next batch.
  {
    constexpr int kMaxBatchSize = 4;
    std::atomic<int> call_count{0};
    std::vector<int> observed_sizes;
    std::promise<void> partial_entered;
    std::promise<void> next_batch_enqueued;
    std::promise<void> allow_partial_finish;
    const std::shared_future<void> release_partial =
        allow_partial_finish.get_future().share();
    bool expire_first_wait = true;
    int leader_wait_calls = 0;
    int next_waiters = 0;

    BatchingEvaluator eval(
        [&call_count, &observed_sizes, &partial_entered, &release_partial](
            float* input, int batch_size,
            std::vector<Evaluator::Evaluation>* outputs) {
          const int idx = call_count.fetch_add(1);
          observed_sizes.push_back(batch_size);
          if (idx == 0) {
            partial_entered.set_value();
            release_partial.wait();
          }
          FillTaggedOutputs(input, batch_size, outputs);
        },
        kMaxBatchSize, std::chrono::hours(1),
        [&expire_first_wait, &leader_wait_calls, &next_waiters,
         &next_batch_enqueued](std::condition_variable& cv,
                               std::unique_lock<std::mutex>& lock,
                               std::chrono::nanoseconds /*timeout*/,
                               const std::function<bool()>& pred) {
          ++leader_wait_calls;
          if (expire_first_wait) {
            expire_first_wait = false;
            return pred();
          }
          ++next_waiters;
          if (next_waiters == kMaxBatchSize - 1) {
            next_batch_enqueued.set_value();
          }
          cv.wait(lock, pred);
          return true;
        },
        [&next_waiters, &next_batch_enqueued](int /*slot*/) {
          ++next_waiters;
          if (next_waiters == kMaxBatchSize - 1) {
            next_batch_enqueued.set_value();
          }
        });

    Evaluator::Evaluation partial_result({}, 0.0f);
    std::thread partial_worker([&eval, &partial_result] {
      partial_result = eval.Evaluate(MakeTaggedState(5));
    });

    partial_entered.get_future().wait();

    std::vector<Evaluator::Evaluation> next_results(
        static_cast<std::size_t>(kMaxBatchSize),
        Evaluator::Evaluation({}, 0.0f));
    std::array<std::thread, static_cast<std::size_t>(kMaxBatchSize)>
        next_workers;
    for (int i = 0; i < kMaxBatchSize; ++i) {
      next_workers[static_cast<std::size_t>(i)] =
          std::thread([&eval, &next_results, i] {
            next_results[static_cast<std::size_t>(i)] =
                eval.Evaluate(MakeTaggedState(30 + i));
          });
    }
    next_batch_enqueued.get_future().wait();
    allow_partial_finish.set_value();

    partial_worker.join();
    for (std::thread& worker : next_workers) {
      worker.join();
    }

    EXPECT_EQ(call_count.load(), 2);
    EXPECT_EQ(leader_wait_calls, 2);
    ASSERT_EQ(observed_sizes.size(), 2U);
    EXPECT_EQ(observed_sizes[0], 1);
    EXPECT_EQ(observed_sizes[1], kMaxBatchSize);
    EXPECT_TRUE(EvaluationMatchesTag(partial_result, 5));
    for (int i = 0; i < kMaxBatchSize; ++i) {
      SCOPED_TRACE(i);
      EXPECT_TRUE(EvaluationMatchesTag(
          next_results[static_cast<std::size_t>(i)], 30 + i));
    }
  }
}

TEST(BatchingEvaluatorTest, ExceptionPropagationWithoutDeadlock) {
  constexpr int kBatchSize = 4;
  std::atomic<int> call_count{0};

  BatchingEvaluator eval(
      [&call_count](float* input, int batch_size,
                    std::vector<Evaluator::Evaluation>* outputs) {
        const int idx = call_count.fetch_add(1);
        if (idx == 0) {
          throw std::runtime_error("synthetic forward failure");
        }
        FillTaggedOutputs(input, batch_size, outputs);
      },
      kBatchSize, std::chrono::hours(1));

  std::atomic<int> caught_count{0};
  std::array<std::thread, static_cast<std::size_t>(kBatchSize)> failing_workers;
  for (int i = 0; i < kBatchSize; ++i) {
    failing_workers[static_cast<std::size_t>(i)] =
        std::thread([&eval, &caught_count, i] {
          try {
            (void)eval.Evaluate(MakeTaggedState(i));
          } catch (const std::runtime_error& err) {
            if (std::string(err.what()) == "synthetic forward failure") {
              caught_count.fetch_add(1);
            }
          }
        });
  }
  for (std::thread& worker : failing_workers) {
    worker.join();
  }
  EXPECT_EQ(caught_count.load(), kBatchSize);

  // Evaluator recovers cleanly for later batches after an exception.
  std::vector<Evaluator::Evaluation> recovered(
      static_cast<std::size_t>(kBatchSize), Evaluator::Evaluation({}, 0.0f));
  std::array<std::thread, static_cast<std::size_t>(kBatchSize)> ok_workers;
  for (int i = 0; i < kBatchSize; ++i) {
    ok_workers[static_cast<std::size_t>(i)] =
        std::thread([&eval, &recovered, i] {
          recovered[static_cast<std::size_t>(i)] =
              eval.Evaluate(MakeTaggedState(50 + i));
        });
  }
  for (std::thread& worker : ok_workers) {
    worker.join();
  }
  for (int i = 0; i < kBatchSize; ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(
        EvaluationMatchesTag(recovered[static_cast<std::size_t>(i)], 50 + i));
  }

  // A partial batch timeout failure propagates to all waiting threads.
  constexpr int kPartialThreads = 2;
  std::mutex partial_wait_mtx;
  std::condition_variable partial_wait_cv;
  int partial_followers = 0;
  int partial_forward_calls = 0;
  int partial_batch_size = 0;

  BatchingEvaluator partial_fail_eval(
      [&partial_forward_calls, &partial_batch_size](
          float* /*input*/, int batch_size,
          std::vector<Evaluator::Evaluation>* /*outputs*/) {
        ++partial_forward_calls;
        partial_batch_size = batch_size;
        throw std::runtime_error("partial batch failure");
      },
      /*max_batch_size=*/4, std::chrono::hours(1),
      [&partial_wait_mtx, &partial_wait_cv, &partial_followers](
          std::condition_variable& /*cv*/, std::unique_lock<std::mutex>& lock,
          std::chrono::nanoseconds /*timeout*/,
          const std::function<bool()>& pred) {
        lock.unlock();
        {
          std::unique_lock<std::mutex> wait_lock(partial_wait_mtx);
          partial_wait_cv.wait(wait_lock, [&partial_followers] {
            return partial_followers == kPartialThreads - 1;
          });
        }
        lock.lock();
        return pred();
      },
      [&partial_wait_mtx, &partial_wait_cv, &partial_followers](int /*slot*/) {
        {
          const std::lock_guard<std::mutex> wait_lock(partial_wait_mtx);
          ++partial_followers;
        }
        partial_wait_cv.notify_all();
      });

  std::atomic<int> partial_caught{0};
  std::array<std::thread, static_cast<std::size_t>(kPartialThreads)>
      partial_workers;
  for (int i = 0; i < kPartialThreads; ++i) {
    partial_workers[static_cast<std::size_t>(i)] =
        std::thread([&partial_fail_eval, &partial_caught, i] {
          try {
            (void)partial_fail_eval.Evaluate(MakeTaggedState(i));
          } catch (const std::runtime_error& err) {
            if (std::string(err.what()) == "partial batch failure") {
              partial_caught.fetch_add(1);
            }
          }
        });
  }
  for (std::thread& worker : partial_workers) {
    worker.join();
  }
  EXPECT_EQ(partial_forward_calls, 1);
  EXPECT_EQ(partial_batch_size, kPartialThreads);
  EXPECT_EQ(partial_caught.load(), kPartialThreads);
}

TEST(BatchingEvaluatorTest, LeaderWaitExceptionUnblocksFollowers) {
  constexpr int kMaxBatchSize = 4;
  constexpr int kNumThreads = 3;
  std::mutex wait_mtx;
  std::condition_variable wait_cv;
  int followers = 0;
  bool fail_wait = true;
  std::atomic<int> forward_calls{0};

  BatchingEvaluator eval(
      [&forward_calls](float* input, int batch_size,
                       std::vector<Evaluator::Evaluation>* outputs) {
        forward_calls.fetch_add(1);
        FillTaggedOutputs(input, batch_size, outputs);
      },
      kMaxBatchSize, std::chrono::hours(1),
      [&wait_mtx, &wait_cv, &followers, &fail_wait](
          std::condition_variable& cv, std::unique_lock<std::mutex>& lock,
          std::chrono::nanoseconds /*timeout*/,
          const std::function<bool()>& pred) {
        if (fail_wait) {
          fail_wait = false;
          lock.unlock();
          {
            std::unique_lock<std::mutex> wait_lock(wait_mtx);
            wait_cv.wait(wait_lock,
                         [&followers] { return followers == kNumThreads - 1; });
          }
          throw std::runtime_error("leader wait failure");
        }
        cv.wait(lock, pred);
        return true;
      },
      [&wait_mtx, &wait_cv, &followers](int /*slot*/) {
        {
          const std::lock_guard<std::mutex> wait_lock(wait_mtx);
          ++followers;
        }
        wait_cv.notify_all();
      });

  std::atomic<int> caught_count{0};
  std::array<std::thread, static_cast<std::size_t>(kNumThreads)> workers;
  for (int i = 0; i < kNumThreads; ++i) {
    workers[static_cast<std::size_t>(i)] =
        std::thread([&eval, &caught_count, i] {
          try {
            (void)eval.Evaluate(MakeTaggedState(i));
          } catch (const std::runtime_error& err) {
            if (std::string(err.what()) == "leader wait failure") {
              caught_count.fetch_add(1);
            }
          }
        });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }
  EXPECT_EQ(caught_count.load(), kNumThreads);
  EXPECT_EQ(forward_calls.load(), 0);

  // A subsequent full batch runs cleanly after a leader wait failure.
  std::vector<Evaluator::Evaluation> recovered(
      static_cast<std::size_t>(kMaxBatchSize), Evaluator::Evaluation({}, 0.0f));
  std::array<std::thread, static_cast<std::size_t>(kMaxBatchSize)> ok_workers;
  for (int i = 0; i < kMaxBatchSize; ++i) {
    ok_workers[static_cast<std::size_t>(i)] =
        std::thread([&eval, &recovered, i] {
          recovered[static_cast<std::size_t>(i)] =
              eval.Evaluate(MakeTaggedState(40 + i));
        });
  }
  for (std::thread& worker : ok_workers) {
    worker.join();
  }
  EXPECT_EQ(forward_calls.load(), 1);
  for (int i = 0; i < kMaxBatchSize; ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(
        EvaluationMatchesTag(recovered[static_cast<std::size_t>(i)], 40 + i));
  }
}

TEST(BatchingEvaluatorTest, OutputSizeMismatchThrows) {
  constexpr int kBatchSize = 3;
  std::atomic<int> mode{0};

  BatchingEvaluator eval(
      [&mode](float* input, int batch_size,
              std::vector<Evaluator::Evaluation>* outputs) {
        const int cur_mode = mode.load();
        if (cur_mode == 0) {
          // Return too few evaluations.
          FillTaggedOutputs(input, batch_size - 1, outputs);
        } else if (cur_mode == 1) {
          // Return too many evaluations.
          FillTaggedOutputs(input, batch_size, outputs);
          outputs->push_back(ExpectedEvaluationForTag(0));
        } else {
          FillTaggedOutputs(input, batch_size, outputs);
        }
      },
      kBatchSize, std::chrono::hours(1));

  for (const int test_mode : {0, 1}) {
    SCOPED_TRACE(test_mode);
    mode.store(test_mode);
    std::atomic<int> mismatch_throws{0};
    std::array<std::thread, static_cast<std::size_t>(kBatchSize)> workers;
    for (int i = 0; i < kBatchSize; ++i) {
      workers[static_cast<std::size_t>(i)] =
          std::thread([&eval, &mismatch_throws, i] {
            try {
              (void)eval.Evaluate(MakeTaggedState(i));
            } catch (const std::runtime_error&) {
              mismatch_throws.fetch_add(1);
            }
          });
    }
    for (std::thread& worker : workers) {
      worker.join();
    }
    EXPECT_EQ(mismatch_throws.load(), kBatchSize);
  }

  // The next valid batch succeeds on the same evaluator.
  mode.store(2);
  std::vector<Evaluator::Evaluation> results(
      static_cast<std::size_t>(kBatchSize), Evaluator::Evaluation({}, 0.0f));
  std::array<std::thread, static_cast<std::size_t>(kBatchSize)> ok_workers;
  for (int i = 0; i < kBatchSize; ++i) {
    ok_workers[static_cast<std::size_t>(i)] = std::thread([&eval, &results, i] {
      results[static_cast<std::size_t>(i)] =
          eval.Evaluate(MakeTaggedState(60 + i));
    });
  }
  for (std::thread& worker : ok_workers) {
    worker.join();
  }
  for (int i = 0; i < kBatchSize; ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(
        EvaluationMatchesTag(results[static_cast<std::size_t>(i)], 60 + i));
  }
}

TEST(BatchingEvaluatorTest, HighConcurrencyBufferPoolReuseStressTest) {
  constexpr int kMaxBatchSize = 8;
  constexpr int kNumThreads = 16;
  constexpr int kItersPerThread = 80;

  std::unordered_set<const float*> seen_buffers;
  int total_batches = 0;
  int total_evaluated = 0;
  int min_batch_size = kMaxBatchSize + 1;
  int max_batch_size = 0;

  BatchingEvaluator eval(
      [&seen_buffers, &total_batches, &total_evaluated, &min_batch_size,
       &max_batch_size](float* input, int batch_size,
                        std::vector<Evaluator::Evaluation>* outputs) {
        min_batch_size = std::min(min_batch_size, batch_size);
        max_batch_size = std::max(max_batch_size, batch_size);
        seen_buffers.insert(input);
        ++total_batches;
        total_evaluated += batch_size;
        FillTaggedOutputs(input, batch_size, outputs);
      },
      kMaxBatchSize, std::chrono::milliseconds(2));

  game::GameState terminal_state(0.0f);
  terminal_state.move(
      game::Action(game::Color::kBlack, game::ActionType::kPass));
  terminal_state.move(
      game::Action(game::Color::kWhite, game::ActionType::kPass));

  std::atomic<int> non_terminal_count{0};
  std::atomic<int> mismatch_count{0};
  std::array<std::thread, static_cast<std::size_t>(kNumThreads)> workers;
  for (int tid = 0; tid < kNumThreads; ++tid) {
    workers[static_cast<std::size_t>(tid)] = std::thread(
        [&eval, &terminal_state, &non_terminal_count, &mismatch_count, tid] {
          for (int iter = 0; iter < kItersPerThread; ++iter) {
            if ((iter % 20) == 0) {
              const Evaluator::Evaluation term = eval.Evaluate(terminal_state);
              if (!term.policy.empty() || term.value != 0.0f) {
                mismatch_count.fetch_add(1);
              }
              continue;
            }
            non_terminal_count.fetch_add(1);
            const int tag = (tid * 7 + iter) % game::kNumBoardPoints;
            const Evaluator::Evaluation res =
                eval.Evaluate(MakeTaggedState(tag));
            if (!EvaluationMatchesTag(res, tag)) {
              mismatch_count.fetch_add(1);
            }
          }
        });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }

  EXPECT_EQ(mismatch_count.load(), 0);
  EXPECT_EQ(total_evaluated, non_terminal_count.load());
  EXPECT_GT(total_batches, 0);
  EXPECT_GE(min_batch_size, 1);
  EXPECT_LE(max_batch_size, kMaxBatchSize);
  EXPECT_LT(seen_buffers.size(), static_cast<std::size_t>(total_batches));
  EXPECT_LE(seen_buffers.size(), static_cast<std::size_t>(kNumThreads));
}

TEST(BatchingEvaluatorTest, EvaluateFeaturesAndBatchChunkingWork) {
  std::vector<int> observed_sizes;
  BatchingEvaluator eval(
      [&observed_sizes](float* input, int batch_size,
                        std::vector<Evaluator::Evaluation>* outputs) {
        observed_sizes.push_back(batch_size);
        FillTaggedOutputs(input, batch_size, outputs);
      },
      /*max_batch_size=*/3, std::chrono::milliseconds(0));

  std::array<float, kFeatureSize> single_features{};
  EncodeFeatures(MakeTaggedState(17), single_features.data());
  const Evaluator::Evaluation single_res =
      eval.EvaluateFeatures(single_features);
  EXPECT_TRUE(EvaluationMatchesTag(single_res, 17));
  ASSERT_EQ(observed_sizes.size(), 1U);
  EXPECT_EQ(observed_sizes[0], 1);

  observed_sizes.clear();
  constexpr int kBatchCount = 5;
  std::vector<float> flat_features(
      static_cast<std::size_t>(kBatchCount) * kFeatureSize, 0.0f);
  for (int i = 0; i < kBatchCount; ++i) {
    EncodeFeatures(
        MakeTaggedState(10 + i),
        flat_features.data() + static_cast<std::size_t>(i) * kFeatureSize);
  }
  const std::vector<Evaluator::Evaluation> batch_res =
      eval.EvaluateFeaturesBatch(flat_features, kBatchCount);
  ASSERT_EQ(batch_res.size(), static_cast<std::size_t>(kBatchCount));
  const std::vector<int> expected_chunks = {3, 2};
  EXPECT_EQ(observed_sizes, expected_chunks);
  for (int i = 0; i < kBatchCount; ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(
        EvaluationMatchesTag(batch_res[static_cast<std::size_t>(i)], 10 + i));
  }

  EXPECT_TRUE(eval.EvaluateFeaturesBatch({}, 0).empty());
  EXPECT_THROW((void)eval.EvaluateFeaturesBatch(flat_features, 4),
               std::invalid_argument);
  EXPECT_THROW((void)eval.EvaluateFeaturesBatch({}, -1), std::invalid_argument);

  class MinimalEvaluator : public Evaluator {
   public:
    Evaluation Evaluate(const game::GameState& /*state*/) override {
      return {{}, 0.0f, 0.0f};
    }
  };
  MinimalEvaluator minimal;
  EXPECT_THROW((void)minimal.EvaluateFeatures(single_features),
               std::logic_error);
}

TEST(BatchingEvaluatorTest, CoalescesPartialBatchWhileForwardInFlight) {
  constexpr int kMaxBatchSize = 8;
  constexpr int kNextArrivals = 3;
  std::atomic<int> call_count{0};
  std::vector<int> observed_sizes;
  std::promise<void> first_entered;
  std::promise<void> allow_first_finish;
  const std::shared_future<void> release_first =
      allow_first_finish.get_future().share();

  std::mutex hook_mtx;
  std::condition_variable hook_cv;
  int followers_in_next = 0;

  // Use zero timeout so without in-flight coalescing every arrival would detach
  // immediately as a size-1 batch instead of coalescing into one size-3 batch.
  BatchingEvaluator eval(
      [&call_count, &observed_sizes, &first_entered, &release_first](
          float* input, int batch_size,
          std::vector<Evaluator::Evaluation>* outputs) {
        const int idx = call_count.fetch_add(1);
        observed_sizes.push_back(batch_size);
        if (idx == 0) {
          first_entered.set_value();
          release_first.wait();
        }
        FillTaggedOutputs(input, batch_size, outputs);
      },
      kMaxBatchSize, std::chrono::milliseconds(0), nullptr,
      [&hook_mtx, &hook_cv, &followers_in_next](int slot) {
        EXPECT_GT(slot, 0);
        {
          const std::lock_guard<std::mutex> lock(hook_mtx);
          ++followers_in_next;
        }
        hook_cv.notify_all();
      });

  Evaluator::Evaluation first_res({}, 0.0f);
  std::vector<Evaluator::Evaluation> next_results(
      static_cast<std::size_t>(kNextArrivals), Evaluator::Evaluation({}, 0.0f));
  ScopedThread first_worker;
  std::array<ScopedThread, static_cast<std::size_t>(kNextArrivals)>
      next_workers;
  ScopedSignal release_guard(&allow_first_finish);

  first_worker.Reset(std::thread(
      [&eval, &first_res] { first_res = eval.Evaluate(MakeTaggedState(1)); }));
  ASSERT_EQ(first_entered.get_future().wait_for(kWaitTimeout),
            std::future_status::ready);

  for (int i = 0; i < kNextArrivals; ++i) {
    next_workers[static_cast<std::size_t>(i)].Reset(
        std::thread([&eval, &next_results, i] {
          next_results[static_cast<std::size_t>(i)] =
              eval.Evaluate(MakeTaggedState(20 + i));
        }));
  }

  // Wait until the leader (slot 0) and both followers (slots 1, 2) have joined
  // the single coalesced batch before releasing the in-flight forward pass.
  bool coalesced = false;
  {
    std::unique_lock<std::mutex> lock(hook_mtx);
    coalesced = hook_cv.wait_for(lock, kWaitTimeout, [&followers_in_next] {
      return followers_in_next == kNextArrivals - 1;
    });
  }
  release_guard.Signal();

  first_worker.Join();
  for (ScopedThread& worker : next_workers) {
    worker.Join();
  }
  ASSERT_TRUE(coalesced);

  EXPECT_EQ(call_count.load(), 2);
  const std::vector<int> expected_sizes = {1, kNextArrivals};
  EXPECT_EQ(observed_sizes, expected_sizes);
  EXPECT_TRUE(EvaluationMatchesTag(first_res, 1));
  for (int i = 0; i < kNextArrivals; ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(EvaluationMatchesTag(next_results[static_cast<std::size_t>(i)],
                                     20 + i));
  }
}

TEST(BatchingEvaluatorTest, PartialBatchRecoversAfterForwardException) {
  constexpr int kMaxBatchSize = 4;
  constexpr int kPartialThreads = 2;
  std::atomic<int> call_count{0};
  std::vector<int> observed_sizes;
  std::mutex wait_mtx;
  std::condition_variable wait_cv;
  int followers = 0;
  bool all_waits_ok = true;

  BatchingEvaluator eval(
      [&call_count, &observed_sizes](
          float* input, int batch_size,
          std::vector<Evaluator::Evaluation>* outputs) {
        const int idx = call_count.fetch_add(1);
        observed_sizes.push_back(batch_size);
        if (idx == 0) {
          throw std::runtime_error("partial forward failure");
        }
        FillTaggedOutputs(input, batch_size, outputs);
      },
      kMaxBatchSize, std::chrono::hours(1),
      [&wait_mtx, &wait_cv, &followers, &all_waits_ok](
          std::condition_variable& /*cv*/, std::unique_lock<std::mutex>& lock,
          std::chrono::nanoseconds /*timeout*/,
          const std::function<bool()>& pred) {
        lock.unlock();
        {
          std::unique_lock<std::mutex> wait_lock(wait_mtx);
          const bool ok = wait_cv.wait_for(
              wait_lock, kWaitTimeout,
              [&followers] { return followers == kPartialThreads - 1; });
          all_waits_ok = all_waits_ok && ok;
          followers = 0;
        }
        lock.lock();
        return pred();
      },
      [&wait_mtx, &wait_cv, &followers](int /*slot*/) {
        {
          const std::lock_guard<std::mutex> wait_lock(wait_mtx);
          ++followers;
        }
        wait_cv.notify_all();
      });

  std::atomic<int> caught_count{0};
  std::array<ScopedThread, static_cast<std::size_t>(kPartialThreads)>
      failing_workers;
  for (int i = 0; i < kPartialThreads; ++i) {
    failing_workers[static_cast<std::size_t>(i)].Reset(
        std::thread([&eval, &caught_count, i] {
          try {
            (void)eval.Evaluate(MakeTaggedState(i));
          } catch (const std::runtime_error& err) {
            if (std::string(err.what()) == "partial forward failure") {
              caught_count.fetch_add(1);
            }
          }
        }));
  }
  for (ScopedThread& worker : failing_workers) {
    worker.Join();
  }
  EXPECT_EQ(caught_count.load(), kPartialThreads);

  // A later partial batch runs without a full batch after the failure clears.
  std::vector<Evaluator::Evaluation> recovered(
      static_cast<std::size_t>(kPartialThreads),
      Evaluator::Evaluation({}, 0.0f));
  std::array<ScopedThread, static_cast<std::size_t>(kPartialThreads)>
      ok_workers;
  for (int i = 0; i < kPartialThreads; ++i) {
    ok_workers[static_cast<std::size_t>(i)].Reset(
        std::thread([&eval, &recovered, i] {
          recovered[static_cast<std::size_t>(i)] =
              eval.Evaluate(MakeTaggedState(50 + i));
        }));
  }
  for (ScopedThread& worker : ok_workers) {
    worker.Join();
  }

  EXPECT_TRUE(all_waits_ok);
  EXPECT_EQ(call_count.load(), 2);
  const std::vector<int> expected_sizes = {kPartialThreads, kPartialThreads};
  EXPECT_EQ(observed_sizes, expected_sizes);
  for (int i = 0; i < kPartialThreads; ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(
        EvaluationMatchesTag(recovered[static_cast<std::size_t>(i)], 50 + i));
  }
}

TEST(BatchingEvaluatorTest, CoalescesPartialBatchWhileFeaturesBatchInFlight) {
  constexpr int kMaxBatchSize = 8;
  constexpr int kBatchCount = 2;
  constexpr int kNextArrivals = 3;
  std::vector<float> flat_features(
      static_cast<std::size_t>(kBatchCount) * kFeatureSize, 0.0f);
  for (int i = 0; i < kBatchCount; ++i) {
    EncodeFeatures(
        MakeTaggedState(1 + i),
        flat_features.data() + static_cast<std::size_t>(i) * kFeatureSize);
  }

  std::atomic<int> call_count{0};
  std::vector<int> observed_sizes;
  std::promise<void> first_entered;
  std::promise<void> allow_first_finish;
  const std::shared_future<void> release_first =
      allow_first_finish.get_future().share();

  std::mutex hook_mtx;
  std::condition_variable hook_cv;
  int followers_in_next = 0;

  BatchingEvaluator eval(
      [&call_count, &observed_sizes, &first_entered, &release_first](
          float* input, int batch_size,
          std::vector<Evaluator::Evaluation>* outputs) {
        const int idx = call_count.fetch_add(1);
        observed_sizes.push_back(batch_size);
        if (idx == 0) {
          first_entered.set_value();
          release_first.wait();
        }
        FillTaggedOutputs(input, batch_size, outputs);
      },
      kMaxBatchSize, std::chrono::milliseconds(0), nullptr,
      [&hook_mtx, &hook_cv, &followers_in_next](int slot) {
        EXPECT_GT(slot, 0);
        {
          const std::lock_guard<std::mutex> lock(hook_mtx);
          ++followers_in_next;
        }
        hook_cv.notify_all();
      });

  std::vector<Evaluator::Evaluation> batch_results;
  std::vector<Evaluator::Evaluation> next_results(
      static_cast<std::size_t>(kNextArrivals), Evaluator::Evaluation({}, 0.0f));
  ScopedThread batch_worker;
  std::array<ScopedThread, static_cast<std::size_t>(kNextArrivals)>
      next_workers;
  ScopedSignal release_guard(&allow_first_finish);

  batch_worker.Reset(std::thread([&eval, &flat_features, &batch_results] {
    batch_results = eval.EvaluateFeaturesBatch(flat_features, kBatchCount);
  }));
  ASSERT_EQ(first_entered.get_future().wait_for(kWaitTimeout),
            std::future_status::ready);

  for (int i = 0; i < kNextArrivals; ++i) {
    next_workers[static_cast<std::size_t>(i)].Reset(
        std::thread([&eval, &next_results, i] {
          next_results[static_cast<std::size_t>(i)] =
              eval.Evaluate(MakeTaggedState(20 + i));
        }));
  }

  bool coalesced = false;
  {
    std::unique_lock<std::mutex> lock(hook_mtx);
    coalesced = hook_cv.wait_for(lock, kWaitTimeout, [&followers_in_next] {
      return followers_in_next == kNextArrivals - 1;
    });
  }
  release_guard.Signal();

  batch_worker.Join();
  for (ScopedThread& worker : next_workers) {
    worker.Join();
  }
  ASSERT_TRUE(coalesced);

  EXPECT_EQ(call_count.load(), 2);
  const std::vector<int> expected_sizes = {kBatchCount, kNextArrivals};
  EXPECT_EQ(observed_sizes, expected_sizes);
  ASSERT_EQ(batch_results.size(), static_cast<std::size_t>(kBatchCount));
  for (int i = 0; i < kBatchCount; ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(EvaluationMatchesTag(batch_results[static_cast<std::size_t>(i)],
                                     1 + i));
  }
  for (int i = 0; i < kNextArrivals; ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(EvaluationMatchesTag(next_results[static_cast<std::size_t>(i)],
                                     20 + i));
  }
}

}  // namespace
