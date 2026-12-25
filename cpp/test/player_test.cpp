#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <latch>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "game/Action.h"
#include "game/GameState.h"
#include "game/game_defs.h"
#include "play/GTP.h"
#include "player/AbstractPlayer.h"
#include "player/Evaluator.h"
#include "player/MCTSPlayer.h"
#include "player/NNEvaluator.h"

namespace {

std::string GetFixtureModelPath() {
  const char* const env_path = std::getenv("ROOST_TEST_MODEL_PT");
  return (env_path != nullptr) ? std::string(env_path) : std::string();
}

testing::AssertionResult CheckValidEvaluation(
    const Evaluator::Evaluation& eval) {
  if (eval.policy.size() != static_cast<std::size_t>(game::kNumActions)) {
    return testing::AssertionFailure()
           << "Unexpected policy size: " << eval.policy.size();
  }
  for (std::size_t i = 0; i < eval.policy.size(); ++i) {
    if (!std::isfinite(eval.policy[i]) || eval.policy[i] < 0.0f) {
      return testing::AssertionFailure()
             << "Invalid policy[" << i << "] = " << eval.policy[i];
    }
  }
  const float sum =
      std::accumulate(eval.policy.begin(), eval.policy.end(), 0.0f);
  if (!std::isfinite(sum) || std::abs(sum - 1.0f) > 1e-3f) {
    return testing::AssertionFailure()
           << "Policy sum is not normalized: " << sum;
  }
  if (!std::isfinite(eval.value) || eval.value < -1.001f ||
      eval.value > 1.001f) {
    return testing::AssertionFailure()
           << "Win value out of range: " << eval.value;
  }
  if (!std::isfinite(eval.score_mean)) {
    return testing::AssertionFailure()
           << "Score mean is not finite: " << eval.score_mean;
  }
  return testing::AssertionSuccess();
}

TEST(NNEvaluatorTest, InvalidArgsAndMissingModelThrow) {
  EXPECT_THROW((void)NNEvaluator("unused.pt", {.max_batch_size = 0}),
               std::invalid_argument);
  EXPECT_THROW((void)NNEvaluator("unused.pt", {.max_batch_size = -2}),
               std::invalid_argument);
  EXPECT_THROW((void)NNEvaluator("unused.pt",
                                 {.max_batch_size = 1,
                                  .timeout = std::chrono::milliseconds(-1)}),
               std::invalid_argument);
  EXPECT_THROW((void)NNEvaluator("/nonexistent/roost_missing_model.pt",
                                 {.max_batch_size = 1}),
               std::runtime_error);
}

TEST(NNEvaluatorTest, SingleThreadEvaluationReturnsFiniteNormalizedOutputs) {
  const std::string model_path = GetFixtureModelPath();
  if (model_path.empty()) {
    GTEST_SKIP() << "Set ROOST_TEST_MODEL_PT to run TorchScript model tests.";
  }

  NNEvaluator eval(model_path, {.max_batch_size = 1});

  game::GameState state(7.5f);
  const Evaluator::Evaluation initial_eval = eval.Evaluate(state);
  EXPECT_TRUE(CheckValidEvaluation(initial_eval));

  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 4, 4));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 2, 2));
  const Evaluator::Evaluation mid_eval = eval.Evaluate(state);
  EXPECT_TRUE(CheckValidEvaluation(mid_eval));

  game::GameState terminal(7.5f);
  terminal.move(game::Action(game::Color::kBlack, game::ActionType::kPass));
  terminal.move(game::Action(game::Color::kWhite, game::ActionType::kPass));
  ASSERT_TRUE(terminal.done());
  const Evaluator::Evaluation term_eval = eval.Evaluate(terminal);
  EXPECT_TRUE(term_eval.policy.empty());
  EXPECT_FLOAT_EQ(term_eval.value, -1.0f);
  EXPECT_FLOAT_EQ(term_eval.score_mean, 0.0f);
}

TEST(NNEvaluatorTest, MultiThreadBatchedMatchesSingleThread) {
  const std::string model_path = GetFixtureModelPath();
  if (model_path.empty()) {
    GTEST_SKIP() << "Set ROOST_TEST_MODEL_PT to run TorchScript model tests.";
  }

  // Six threads on max batch 4 exercise both full and partial batches.
  constexpr int kNumThreads = 6;
  constexpr int kMaxBatchSize = 4;

  std::vector<game::GameState> states;
  for (int i = 0; i < kNumThreads; ++i) {
    game::GameState state(7.5f);
    state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay,
                            i / game::kBoardSize, i % game::kBoardSize));
    states.push_back(std::move(state));
  }

  NNEvaluator batched_eval(model_path, {.max_batch_size = kMaxBatchSize});
  std::vector<Evaluator::Evaluation> batched_results(
      static_cast<std::size_t>(kNumThreads), Evaluator::Evaluation({}, 0.0f));
  std::latch start_gate(kNumThreads);
  std::vector<std::thread> workers;
  for (int i = 0; i < kNumThreads; ++i) {
    workers.push_back(
        std::thread([&batched_eval, &states, &batched_results, &start_gate, i] {
          start_gate.arrive_and_wait();
          batched_results[static_cast<std::size_t>(i)] =
              batched_eval.Evaluate(states[static_cast<std::size_t>(i)]);
        }));
  }
  for (std::thread& worker : workers) {
    worker.join();
  }

  NNEvaluator single_eval(model_path, {.max_batch_size = 1});
  for (int i = 0; i < kNumThreads; ++i) {
    SCOPED_TRACE(i);
    const Evaluator::Evaluation& batched =
        batched_results[static_cast<std::size_t>(i)];
    ASSERT_TRUE(CheckValidEvaluation(batched));
    const Evaluator::Evaluation single =
        single_eval.Evaluate(states[static_cast<std::size_t>(i)]);
    ASSERT_TRUE(CheckValidEvaluation(single));
    EXPECT_NEAR(batched.value, single.value, 1e-4f);
    EXPECT_NEAR(batched.score_mean, single.score_mean, 1e-4f);
    for (std::size_t a = 0; a < single.policy.size(); ++a) {
      EXPECT_NEAR(batched.policy[a], single.policy[a], 1e-4f);
    }
  }
}

TEST(NNEvaluatorTest, MctsAndGtpRunWithModel) {
  const std::string model_path = GetFixtureModelPath();
  if (model_path.empty()) {
    GTEST_SKIP() << "Set ROOST_TEST_MODEL_PT to run TorchScript model tests.";
  }

  auto eval = std::make_shared<NNEvaluator>(
      model_path, NNEvaluator::Options{.max_batch_size = 1});
  auto engine = std::make_shared<MCTSPlayer>(eval, /*playouts=*/12,
                                             /*eval_mode=*/true);

  const game::GameState state(7.5f);
  std::string playout_log;
  const game::Action move = engine->get_move(state, &playout_log);
  EXPECT_TRUE(state.is_legal_action(move));
  EXPECT_NE(playout_log.find("C["), std::string::npos);

  GTP gtp(engine);
  std::istringstream in("eval_state\nquit\n");
  std::ostringstream out;
  std::ostringstream err;
  gtp.run(in, out, err);
  const std::string output = out.str();
  EXPECT_NE(output.find("= winrate "), std::string::npos);
  EXPECT_NE(output.find(" score_mean "), std::string::npos);
  EXPECT_NE(output.find(" best_move "), std::string::npos);
}

TEST(NNEvaluatorTest, Float16PrecisionOnCudaReturnsValidOutputs) {
#ifdef USE_CPU_ONLY
  GTEST_SKIP() << "FP16 requires a CUDA build.";
#else
  if (!torch::cuda::is_available()) {
    GTEST_SKIP() << "FP16 requires CUDA hardware.";
  }
  const std::string model_path = GetFixtureModelPath();
  if (model_path.empty()) {
    GTEST_SKIP() << "Set ROOST_TEST_MODEL_PT to run TorchScript model tests.";
  }

  NNEvaluator fp32_eval(
      model_path,
      {.max_batch_size = 2, .precision = NNEvaluator::Precision::kFloat32});
  NNEvaluator fp16_eval(
      model_path,
      {.max_batch_size = 2, .precision = NNEvaluator::Precision::kFloat16});
  EXPECT_FALSE(fp32_eval.uses_fp16());
  EXPECT_TRUE(fp16_eval.uses_fp16());

  game::GameState state(7.5f);
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 4, 4));
  const Evaluator::Evaluation fp32_res = fp32_eval.Evaluate(state);
  const Evaluator::Evaluation fp16_res = fp16_eval.Evaluate(state);
  ASSERT_TRUE(CheckValidEvaluation(fp32_res));
  ASSERT_TRUE(CheckValidEvaluation(fp16_res));
  EXPECT_NEAR(fp16_res.value, fp32_res.value, 5e-2f);
  EXPECT_NEAR(fp16_res.score_mean, fp32_res.score_mean, 5e-2f);
#endif
}

TEST(NNEvaluatorTest, Float16RequestFallsBackToFloat32OnCpu) {
#ifndef USE_CPU_ONLY
  if (torch::cuda::is_available()) {
    GTEST_SKIP() << "CPU fallback test runs only without CUDA.";
  }
#endif
  const std::string model_path = GetFixtureModelPath();
  if (model_path.empty()) {
    GTEST_SKIP() << "Set ROOST_TEST_MODEL_PT to run TorchScript model tests.";
  }

  NNEvaluator fp32_eval(
      model_path,
      {.max_batch_size = 2, .precision = NNEvaluator::Precision::kFloat32});
  NNEvaluator fp16_eval(
      model_path,
      {.max_batch_size = 2, .precision = NNEvaluator::Precision::kFloat16});
  EXPECT_FALSE(fp32_eval.uses_fp16());
  EXPECT_FALSE(fp16_eval.uses_fp16());

  game::GameState state(7.5f);
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 4, 4));
  const Evaluator::Evaluation fp32_res = fp32_eval.Evaluate(state);
  const Evaluator::Evaluation fp16_res = fp16_eval.Evaluate(state);
  ASSERT_TRUE(CheckValidEvaluation(fp32_res));
  ASSERT_TRUE(CheckValidEvaluation(fp16_res));
  EXPECT_NEAR(fp16_res.value, fp32_res.value, 1e-4f);
  EXPECT_NEAR(fp16_res.score_mean, fp32_res.score_mean, 1e-4f);
}

}  // namespace
