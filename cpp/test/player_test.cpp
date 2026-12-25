#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <memory>
#include <numeric>
#include <thread>
#include <vector>

#include "game/GameState.h"
#include "game/game_defs.h"
#include "play/GTP.h"
#include "player/AbstractPlayer.h"
#include "player/Evaluator.h"
#include "player/MCTSPlayer.h"
#include "player/NNEvaluator.h"
#include "player/RandomPlayer.h"

namespace {

TEST(PlayerTest, DISABLED_GameSpeedTest) {
  constexpr std::size_t kNumIters = 10;
  constexpr std::size_t kNumGames = 1000;
  double sum = 0.0;
  for (std::size_t j = 0; j < kNumIters; ++j) {
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kNumGames; ++i) {
      game::GameState state(7.5f);
      RandomPlayer black_player;
      RandomPlayer white_player;
      while (!state.done()) {
        if (state.get_turn() == game::Color::kBlack) {
          state.move(black_player.get_move(state));
        } else {
          state.move(white_player.get_move(state));
        }
      }
    }
    const auto end = std::chrono::steady_clock::now();
    const std::chrono::duration<double> diff = end - start;
    sum += diff.count();
  }
  std::cout << "avg: " << std::fixed << sum / kNumIters << '\n';
}

TEST(PlayerTest, DISABLED_MultiThreadNNTest) {
  constexpr std::size_t kNumThreads = 16;
  std::shared_ptr<Evaluator> eval = std::make_shared<NNEvaluator>(
      "net3.pt",
      NNEvaluator::Options{.max_batch_size = static_cast<int>(kNumThreads)});
  std::vector<game::GameState> states;
  std::vector<float> evals(kNumThreads, 0.0f);
  states.reserve(kNumThreads);
  RandomPlayer black_player;
  RandomPlayer white_player;
  for (std::size_t i = 0; i < kNumThreads; ++i) {
    states.emplace_back(7.5f);
    states[i].move(black_player.get_move(states[i]));
    states[i].move(white_player.get_move(states[i]));
  }
  auto task = [&eval, &states, &evals](std::size_t tid) {
    const Evaluator::Evaluation x = eval->Evaluate(states[tid]);
    evals[tid] = x.value;
    ASSERT_TRUE(evals[tid] < 1.001f && evals[tid] > -1.001f);
    const float sum = std::accumulate(x.policy.begin(), x.policy.end(), 0.0f);
    ASSERT_TRUE(sum > 1.0f - 1e-3f && sum < 1.0f + 1e-3f);
  };

  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);
  for (std::size_t i = 0; i < kNumThreads; ++i) {
    threads.emplace_back(task, i);
  }
  for (auto& worker : threads) {
    worker.join();
  }
  std::shared_ptr<Evaluator> st_eval = std::make_shared<NNEvaluator>(
      "net3.pt", NNEvaluator::Options{.max_batch_size = 1});
  for (std::size_t i = 0; i < kNumThreads; ++i) {
    const Evaluator::Evaluation x = st_eval->Evaluate(states[i]);
    ASSERT_LT(std::abs(x.value - evals[i]), 1e-4f);
  }
}

TEST(PlayerTest, DISABLED_GTPTest) {
  std::shared_ptr<Evaluator> eval = std::make_shared<NNEvaluator>(
      "lognet43.pt", NNEvaluator::Options{.max_batch_size = 1});
  std::shared_ptr<AbstractPlayer> engine =
      std::make_shared<MCTSPlayer>(eval, 100, true);
  GTP gtp_runner(engine);
  gtp_runner.run();
}

}  // namespace
