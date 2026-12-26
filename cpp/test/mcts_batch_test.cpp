#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <latch>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "game/Action.h"
#include "game/GameState.h"
#include "game/game_defs.h"
#include "player/BatchingEvaluator.h"
#include "player/Evaluator.h"
#include "player/MCTSPlayer.h"
#include "player/MCTS_defs.h"

namespace {

constexpr std::size_t kArea = static_cast<std::size_t>(game::kNumBoardPoints);

int SumLoggedVisits(const std::string& log) {
  const std::size_t open = log.find("C[");
  const std::size_t close = log.find(']', open);
  if (open == std::string::npos || close == std::string::npos) {
    return -1;
  }
  const std::string body = log.substr(open + 2, close - open - 2);
  int total = 0;
  std::istringstream ss(body);
  std::string token;
  while (std::getline(ss, token, ',')) {
    if (token.empty()) {
      continue;
    }
    int idx = -1;
    int count = 0;
    std::istringstream pair_ss(token);
    if (pair_ss >> idx >> count) {
      total += count;
    }
  }
  return total;
}

std::vector<float> MakeUniformBoardPolicy() {
  std::vector<float> policy(static_cast<std::size_t>(game::kNumActions), 0.0f);
  const float prob = 1.0f / static_cast<float>(game::kNumBoardPoints);
  for (int i = 0; i < game::kNumBoardPoints; ++i) {
    policy[static_cast<std::size_t>(i)] = prob;
  }
  return policy;
}

std::optional<int> DecodeSingleBlackStone(const float* const slot_data) {
  std::optional<int> found;
  for (std::size_t i = 0; i < kArea; ++i) {
    // After Black plays move 1, White is to move so Black sits in channel 1.
    if (slot_data[kArea + i] > 0.5f) {
      if (found.has_value()) {
        return std::nullopt;
      }
      found = static_cast<int>(i);
    }
  }
  return found;
}

class UniformBoardEvaluator : public Evaluator {
 public:
  Evaluation Evaluate(const game::GameState& /*state*/) override {
    return {MakeUniformBoardPolicy(), 0.0f, 0.0f};
  }
};

TEST(MctsVirtualLossTest, InvalidThreadCountThrowsAndExcessThreadsSucceed) {
  auto eval = std::make_shared<UniformBoardEvaluator>();
  EXPECT_THROW(
      (void)MCTSPlayer(eval, /*playouts=*/10, /*eval_mode=*/true,
                       /*use_pcr=*/false, 0, 0, kDefaultScoreUtilityWeight,
                       /*score_only=*/false,
                       /*min_pass_stones=*/0, 0.0f,
                       /*num_search_threads=*/0),
      std::invalid_argument);
  EXPECT_THROW(
      (void)MCTSPlayer(eval, /*playouts=*/10, /*eval_mode=*/true,
                       /*use_pcr=*/false, 0, 0, kDefaultScoreUtilityWeight,
                       /*score_only=*/false,
                       /*min_pass_stones=*/0, 0.0f,
                       /*num_search_threads=*/-2),
      std::invalid_argument);
  EXPECT_THROW(
      (void)MCTSPlayer(eval, /*playouts=*/10, /*eval_mode=*/true,
                       /*use_pcr=*/false, 0, 0, kDefaultScoreUtilityWeight,
                       /*score_only=*/false,
                       /*min_pass_stones=*/0, 0.0f,
                       /*num_search_threads=*/kMaxSearchThreads + 1),
      std::invalid_argument);

  const game::GameState state(7.5f);
  MCTSPlayer excess_player(eval, /*playouts=*/3, /*eval_mode=*/true,
                           /*use_pcr=*/false, 0, 0, kDefaultScoreUtilityWeight,
                           /*score_only=*/false, /*min_pass_stones=*/0,
                           kDefaultDynamicScoreUtilityWeight,
                           /*num_search_threads=*/8);
  std::string log;
  const game::Action move = excess_player.get_move(state, &log);
  EXPECT_TRUE(state.is_legal_action(move));
  EXPECT_EQ(SumLoggedVisits(log), 3);
  EXPECT_EQ(excess_player.total_virtual_loss(), 0);

  MCTSPlayer single_budget_player(
      eval, /*playouts=*/1, /*eval_mode=*/true, /*use_pcr=*/false, 0, 0,
      kDefaultScoreUtilityWeight, /*score_only=*/false, /*min_pass_stones=*/0,
      kDefaultDynamicScoreUtilityWeight, /*num_search_threads=*/4);
  std::string single_log;
  const game::Action single_move =
      single_budget_player.get_move(state, &single_log);
  EXPECT_TRUE(state.is_legal_action(single_move));
  EXPECT_EQ(SumLoggedVisits(single_log), 1);
  EXPECT_EQ(single_budget_player.total_virtual_loss(), 0);
}

TEST(MctsVirtualLossTest, ParallelPlayoutsMatchExactBudgetAndEvalState) {
  constexpr int kPlayouts = 40;
  auto eval = std::make_shared<UniformBoardEvaluator>();
  MCTSPlayer player(eval, kPlayouts, /*eval_mode=*/true, /*use_pcr=*/false, 0,
                    0, kDefaultScoreUtilityWeight, /*score_only=*/false,
                    /*min_pass_stones=*/0, kDefaultDynamicScoreUtilityWeight,
                    /*num_search_threads=*/4);

  const game::GameState root(7.5f);
  std::string log;
  const game::Action move = player.get_move(root, &log);
  EXPECT_TRUE(root.is_legal_action(move));
  EXPECT_EQ(SumLoggedVisits(log), kPlayouts);
  EXPECT_EQ(player.total_virtual_loss(), 0);

  const float wr_before = player.get_wr(root);
  const float score_before = player.get_score_mean(root);
  std::string eval_log_a;
  std::string eval_log_b;
  const AbstractPlayer::EvalResult eval_a =
      player.eval_state(root, &eval_log_a);
  const AbstractPlayer::EvalResult eval_b =
      player.eval_state(root, &eval_log_b);
  EXPECT_TRUE(root.is_legal_action(eval_a.best_move));
  EXPECT_TRUE(root.is_legal_action(eval_b.best_move));
  EXPECT_EQ(SumLoggedVisits(eval_log_a), kPlayouts * 2);
  EXPECT_EQ(SumLoggedVisits(eval_log_b), kPlayouts * 2);
  EXPECT_FLOAT_EQ(player.get_wr(root), wr_before);
  EXPECT_FLOAT_EQ(player.get_score_mean(root), score_before);
  EXPECT_EQ(player.total_virtual_loss(), 0);
}

TEST(MctsVirtualLossTest,
     BatchingEvaluatorFormsConcurrentBatchesAcrossThreads) {
  constexpr int kThreads = 4;
  constexpr int kPlayouts = 16;

  std::mutex stats_mtx;
  std::vector<int> observed_sizes;
  std::unordered_set<int> first_wave_stones;
  bool first_root_wait = true;

  auto batch_eval = std::make_shared<BatchingEvaluator>(
      [&stats_mtx, &observed_sizes, &first_wave_stones](
          float* const input, const int batch_size,
          std::vector<Evaluator::Evaluation>* const outputs) {
        const std::lock_guard<std::mutex> lock(stats_mtx);
        observed_sizes.push_back(batch_size);
        if (observed_sizes.size() == 2U) {
          for (int s = 0; s < batch_size; ++s) {
            const float* const slot =
                input +
                static_cast<std::size_t>(s) * BatchingEvaluator::kFeatureFloats;
            const std::optional<int> stone = DecodeSingleBlackStone(slot);
            if (stone.has_value()) {
              first_wave_stones.insert(*stone);
            }
          }
        }
        for (int s = 0; s < batch_size; ++s) {
          outputs->push_back({MakeUniformBoardPolicy(), 0.0f, 0.0f});
        }
      },
      /*max_batch_size=*/kThreads, std::chrono::hours(1),
      [&first_root_wait](std::condition_variable& cv,
                         std::unique_lock<std::mutex>& lock,
                         std::chrono::nanoseconds /*timeout*/,
                         const std::function<bool()>& pred) {
        if (first_root_wait) {
          first_root_wait = false;
          return pred();
        }
        cv.wait(lock, pred);
        return true;
      });

  MCTSPlayer player(batch_eval, kPlayouts, /*eval_mode=*/true,
                    /*use_pcr=*/false, 0, 0, kDefaultScoreUtilityWeight,
                    /*score_only=*/false, /*min_pass_stones=*/0,
                    kDefaultDynamicScoreUtilityWeight, kThreads);

  const game::GameState state(7.5f);
  std::string log;
  const game::Action move = player.get_move(state, &log);
  EXPECT_TRUE(state.is_legal_action(move));
  EXPECT_EQ(SumLoggedVisits(log), kPlayouts);
  EXPECT_EQ(player.total_virtual_loss(), 0);

  const std::vector<int> expected_sizes = {1, kThreads, kThreads, kThreads,
                                           kThreads};
  EXPECT_EQ(observed_sizes, expected_sizes);
  EXPECT_EQ(first_wave_stones.size(), static_cast<std::size_t>(kThreads));
}

TEST(MctsVirtualLossTest, VirtualLossDiversifiesSkewedPriorWave) {
  constexpr int kThreads = 4;
  constexpr int kMoveA = 2 * game::kBoardSize + 2;
  constexpr int kMoveB = 2 * game::kBoardSize + 6;
  constexpr int kMoveC = 6 * game::kBoardSize + 2;
  constexpr int kMoveD = 6 * game::kBoardSize + 6;

  class SkewedBarrierEvaluator : public Evaluator {
   public:
    explicit SkewedBarrierEvaluator(const float root_score_norm = 0.0f)
        : root_score_norm_(root_score_norm) {}

    Evaluation Evaluate(const game::GameState& state) override {
      const int call_id = calls_.fetch_add(1);
      if (call_id == 0) {
        std::vector<float> policy(static_cast<std::size_t>(game::kNumActions),
                                  0.0f);
        policy[static_cast<std::size_t>(kMoveA)] = 0.50f;
        policy[static_cast<std::size_t>(kMoveB)] = 0.25f;
        policy[static_cast<std::size_t>(kMoveC)] = 0.15f;
        policy[static_cast<std::size_t>(kMoveD)] = 0.10f;
        return {std::move(policy), 0.0f, root_score_norm_};
      }
      const game::Color* const board = state.get_board(0);
      int played_idx = -1;
      for (int i = 0; i < game::kNumBoardPoints; ++i) {
        if (board[i] == game::Color::kBlack) {
          played_idx = i;
          break;
        }
      }
      {
        const std::lock_guard<std::mutex> lock(seen_mtx_);
        seen_moves_.insert(played_idx);
      }
      wave_latch_.arrive_and_wait();
      return {MakeUniformBoardPolicy(), 0.0f, root_score_norm_};
    }

    std::unordered_set<int> seen_moves() {
      const std::lock_guard<std::mutex> lock(seen_mtx_);
      return seen_moves_;
    }

   private:
    float root_score_norm_ = 0.0f;
    std::atomic<int> calls_{0};
    std::latch wave_latch_{kThreads};
    std::mutex seen_mtx_;
    std::unordered_set<int> seen_moves_;
  };

  auto eval = std::make_shared<SkewedBarrierEvaluator>();
  MCTSPlayer player(eval, /*playouts=*/kThreads, /*eval_mode=*/true,
                    /*use_pcr=*/false, 0, 0, kDefaultScoreUtilityWeight,
                    /*score_only=*/false, /*min_pass_stones=*/0,
                    kDefaultDynamicScoreUtilityWeight, kThreads);

  const game::GameState state(7.5f);
  std::string log;
  const game::Action move = player.get_move(state, &log);
  EXPECT_TRUE(state.is_legal_action(move));
  EXPECT_EQ(SumLoggedVisits(log), kThreads);
  EXPECT_EQ(player.total_virtual_loss(), 0);

  const std::unordered_set<int> expected = {kMoveA, kMoveB, kMoveC, kMoveD};
  EXPECT_EQ(eval->seen_moves(), expected);

  // Confirm score_only mode still spreads threads on a -60 point losing root.
  auto losing_eval = std::make_shared<SkewedBarrierEvaluator>(-3.0f);
  MCTSPlayer score_only_player(
      losing_eval, /*playouts=*/kThreads, /*eval_mode=*/true, /*use_pcr=*/false,
      0, 0, kDefaultScoreUtilityWeight, /*score_only=*/true,
      /*min_pass_stones=*/0, /*c_score_dynamic=*/0.0f, kThreads);
  const game::GameState zero_komi_state(0.0f);
  std::string score_only_log;
  const game::Action score_only_move =
      score_only_player.get_move(zero_komi_state, &score_only_log);
  EXPECT_TRUE(zero_komi_state.is_legal_action(score_only_move));
  EXPECT_EQ(SumLoggedVisits(score_only_log), kThreads);
  EXPECT_EQ(score_only_player.total_virtual_loss(), 0);
  EXPECT_EQ(losing_eval->seen_moves(), expected);
}

TEST(MctsVirtualLossTest, DuplicateLeafExpansionFoldsAllEvaluations) {
  constexpr int kThreads = 4;
  // Fill 79 squares with White stones so (0, 0) and (8, 8) are both suicide
  // for Black, leaving PASS as the single legal action.
  game::GameState single_move_state(0.0f);
  for (int row = 0; row < game::kBoardSize; ++row) {
    for (int col = 0; col < game::kBoardSize; ++col) {
      if ((row == 0 && col == 0) || (row == 8 && col == 8)) {
        continue;
      }
      single_move_state.move(
          game::Action(game::Color::kBlack, game::ActionType::kPass));
      single_move_state.move(
          game::Action(game::Color::kWhite, game::ActionType::kPlay, row, col));
    }
  }
  const std::vector<int>* const legal =
      single_move_state.get_legal_action_indexes();
  ASSERT_NE(legal, nullptr);
  ASSERT_EQ(legal->size(), 1U);
  ASSERT_EQ((*legal)[0], game::kPassActionIndex);

  class ConcurrentLeafEvaluator : public Evaluator {
   public:
    Evaluation Evaluate(const game::GameState& /*state*/) override {
      const int call_id = calls_.fetch_add(1);
      if (call_id == 0) {
        return {MakeUniformBoardPolicy(), 0.0f, 0.0f};
      }
      wave_latch_.arrive_and_wait();
      constexpr std::array<float, kThreads> kWins = {0.0f, 0.4f, 0.8f, 1.0f};
      constexpr std::array<float, kThreads> kScores = {-0.5f, 0.0f, 0.5f, 1.0f};
      const auto slot = static_cast<std::size_t>((call_id - 1) % kThreads);
      return {MakeUniformBoardPolicy(), kWins[slot], kScores[slot]};
    }

   private:
    std::atomic<int> calls_{0};
    std::latch wave_latch_{kThreads};
  };

  auto eval = std::make_shared<ConcurrentLeafEvaluator>();
  MCTSPlayer player(eval, /*playouts=*/kThreads, /*eval_mode=*/true,
                    /*use_pcr=*/false, 0, 0, kDefaultScoreUtilityWeight,
                    /*score_only=*/false, /*min_pass_stones=*/0,
                    kDefaultDynamicScoreUtilityWeight, kThreads);
  std::string log;
  const game::Action move = player.get_move(single_move_state, &log);
  EXPECT_EQ(move.get_type(), game::ActionType::kPass);
  EXPECT_EQ(SumLoggedVisits(log), kThreads);
  EXPECT_EQ(player.total_virtual_loss(), 0);

  game::GameState child = single_move_state;
  child.move(move);
  // Mean win = (0.0 + 0.4 + 0.8 + 1.0) / 4 = 0.55 -> wr = (0.55 + 1) / 2 =
  // 0.775.
  EXPECT_NEAR(player.get_wr(child), 0.775f, 1e-5f);
  // Mean score = ((-0.5 + 0.0 + 0.5 + 1.0) / 4) * 20 = 5.0 points.
  EXPECT_NEAR(player.get_score_mean(child), 5.0f, 1e-4f);
}

TEST(MctsVirtualLossTest, EvaluatorExceptionRollsBackVirtualLossAndRecovers) {
  constexpr int kThreads = 4;

  class FailingWaveEvaluator : public Evaluator {
   public:
    Evaluation Evaluate(const game::GameState& /*state*/) override {
      const int call_id = calls_.fetch_add(1);
      if (call_id == 0) {
        return {MakeUniformBoardPolicy(), 0.0f, 0.0f};
      }
      if (fail_first_wave_.load() && call_id <= kThreads) {
        wave_latch_.arrive_and_wait();
        if (call_id == 1) {
          throw std::runtime_error("synthetic eval failure");
        }
      }
      return {MakeUniformBoardPolicy(), 0.0f, 0.0f};
    }

    void DisableFailures() { fail_first_wave_.store(false); }

   private:
    std::atomic<int> calls_{0};
    std::atomic<bool> fail_first_wave_{true};
    std::latch wave_latch_{kThreads};
  };

  auto eval = std::make_shared<FailingWaveEvaluator>();
  MCTSPlayer player(eval, /*playouts=*/12, /*eval_mode=*/true,
                    /*use_pcr=*/false, 0, 0, kDefaultScoreUtilityWeight,
                    /*score_only=*/false, /*min_pass_stones=*/0,
                    kDefaultDynamicScoreUtilityWeight, kThreads);

  const game::GameState state(7.5f);
  EXPECT_THROW((void)player.get_move(state), std::runtime_error);
  EXPECT_EQ(player.total_virtual_loss(), 0);

  eval->DisableFailures();
  std::string log;
  const game::Action recovered_move = player.get_move(state, &log);
  EXPECT_TRUE(state.is_legal_action(recovered_move));
  EXPECT_GE(SumLoggedVisits(log), 12);
  EXPECT_EQ(player.total_virtual_loss(), 0);
}

TEST(MctsVirtualLossTest, EarlyStopStopsParallelWorkersCleanly) {
  constexpr int kThreads = 4;
  constexpr int kPlayouts = 60;
  constexpr int kDominantMove = 4 * game::kBoardSize + 4;

  class DominantParallelEvaluator : public Evaluator {
   public:
    Evaluation Evaluate(const game::GameState& state) override {
      calls_.fetch_add(1);
      if (state.get_num_turns() == 0) {
        std::vector<float> policy(static_cast<std::size_t>(game::kNumActions),
                                  0.0f);
        policy[static_cast<std::size_t>(kDominantMove)] = 0.99f;
        const float tail =
            0.01f / static_cast<float>(game::kNumBoardPoints - 1);
        for (int i = 0; i < game::kNumBoardPoints; ++i) {
          if (i != kDominantMove) {
            policy[static_cast<std::size_t>(i)] = tail;
          }
        }
        return {std::move(policy), 0.2f, 0.0f};
      }
      const game::Color* const board = state.get_board(0);
      const float win =
          (board[kDominantMove] == game::Color::kBlack) ? 0.9f : -0.9f;
      return {MakeUniformBoardPolicy(), win, 0.0f};
    }

    [[nodiscard]] int calls() const { return calls_.load(); }

   private:
    std::atomic<int> calls_{0};
  };

  const game::GameState root(7.5f);

  // EarlyStop::kEnabled stops parallel workers early even when logging visits.
  auto early_eval = std::make_shared<DominantParallelEvaluator>();
  MCTSPlayer early_player(early_eval, kPlayouts, /*eval_mode=*/true,
                          /*use_pcr=*/false, 0, 0, kDefaultScoreUtilityWeight,
                          /*score_only=*/false, /*min_pass_stones=*/0,
                          kDefaultDynamicScoreUtilityWeight, kThreads,
                          MCTSPlayer::EarlyStop::kEnabled);
  std::string early_log;
  const game::Action early_move = early_player.get_move(root, &early_log);
  EXPECT_EQ(early_move.get_index(), kDominantMove);
  EXPECT_LT(early_eval->calls(), 48);
  EXPECT_LT(SumLoggedVisits(early_log), kPlayouts);
  EXPECT_EQ(early_player.total_virtual_loss(), 0);

  // Default (EarlyStop::kDisabled) runs the full budget.
  auto full_eval = std::make_shared<DominantParallelEvaluator>();
  MCTSPlayer full_player(full_eval, kPlayouts, /*eval_mode=*/true,
                         /*use_pcr=*/false, 0, 0, kDefaultScoreUtilityWeight,
                         /*score_only=*/false, /*min_pass_stones=*/0,
                         kDefaultDynamicScoreUtilityWeight, kThreads);
  std::string full_log;
  const game::Action full_move = full_player.get_move(root, &full_log);
  EXPECT_EQ(full_move.get_index(), kDominantMove);
  EXPECT_EQ(SumLoggedVisits(full_log), kPlayouts);
  EXPECT_EQ(full_player.total_virtual_loss(), 0);

  // eval_state runs the full budget even when EarlyStop::kEnabled is set.
  auto eval_state_eval = std::make_shared<DominantParallelEvaluator>();
  MCTSPlayer eval_state_player(
      eval_state_eval, kPlayouts, /*eval_mode=*/true, /*use_pcr=*/false, 0, 0,
      kDefaultScoreUtilityWeight, /*score_only=*/false, /*min_pass_stones=*/0,
      kDefaultDynamicScoreUtilityWeight, kThreads,
      MCTSPlayer::EarlyStop::kEnabled);
  const AbstractPlayer::EvalResult eval_res =
      eval_state_player.eval_state(root, nullptr);
  EXPECT_EQ(eval_res.best_move.get_index(), kDominantMove);
  EXPECT_GE(eval_state_eval->calls(), kPlayouts + 1);
  EXPECT_EQ(eval_state_player.total_virtual_loss(), 0);
}

}  // namespace
