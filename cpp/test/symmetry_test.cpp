#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "game/Action.h"
#include "game/GameState.h"
#include "game/game_defs.h"
#include "player/BatchingEvaluator.h"
#include "player/Evaluator.h"
#include "player/SymmetryEvaluator.h"

namespace {

constexpr std::size_t kArea = static_cast<std::size_t>(game::kNumBoardPoints);
constexpr std::size_t kActions = static_cast<std::size_t>(game::kNumActions);

std::pair<int, int> ExpectedForwardPoint(const int sym, const int row,
                                         const int col) {
  constexpr int kMax = game::kBoardSize - 1;
  int dst_row = row;
  int dst_col = col;
  const int rot = sym % 4;
  if (rot == 1) {
    dst_row = kMax - col;
    dst_col = row;
  } else if (rot == 2) {
    dst_row = kMax - row;
    dst_col = kMax - col;
  } else if (rot == 3) {
    dst_row = col;
    dst_col = kMax - row;
  }
  if (sym >= 4) {
    dst_col = kMax - dst_col;
  }
  return {dst_row, dst_col};
}

// Returns a policy proportional to channel 0 board activations plus fixed pass
// and coupon scores, and a value derived from the top-left corner cell.
class AsymmetricMockEvaluator : public Evaluator {
 public:
  Evaluation Evaluate(const game::GameState& state) override {
    if (state.done()) {
      return {{}, -1.0f, 0.0f};
    }
    std::array<float, kFeatureSize> features{};
    EncodeFeatures(state, features.data());
    return EvaluateFeatures(features);
  }

  Evaluation EvaluateFeatures(
      std::span<const float, kFeatureSize> features) override {
    calls_.fetch_add(1);
    std::vector<float> policy(kActions, 0.0f);
    for (std::size_t i = 0; i < kArea; ++i) {
      policy[i] = features[i] * 0.75f + features[kArea + i] * 0.125f;
    }
    policy[static_cast<std::size_t>(game::kPassActionIndex)] = 0.075f;
    policy[static_cast<std::size_t>(game::kCouponActionIndex)] = 0.05f;
    // Value depends on where the channel-0 stone lands (breaks D4 invariance).
    float value = 0.0f;
    float score = 0.0f;
    for (std::size_t i = 0; i < kArea; ++i) {
      if (features[i] > 0.5f) {
        value += static_cast<float>(i) / static_cast<float>(kArea);
        score += static_cast<float>(i) * 0.05f;
      }
    }
    return {std::move(policy), value, score};
  }

  [[nodiscard]] int calls() const { return calls_.load(); }

 private:
  std::atomic<int> calls_{0};
};

TEST(SymmetryEvaluatorTest, FixedGoldenCoordinatesMatchNumpyRot90AndFlip) {
  // Expected destinations for (row=0, col=1) on a 9x9 grid under np.rot90(k)
  // followed by a horizontal flip when sym >= 4.
  constexpr std::array<std::pair<int, int>, kNumDihedralSymmetries> kGolden = {{
      {0, 1},
      {7, 0},
      {8, 7},
      {1, 8},
      {0, 7},
      {7, 8},
      {8, 1},
      {1, 0},
  }};
  constexpr std::size_t kOrigIdx = 0 * game::kBoardSize + 1;
  std::array<float, kFeatureSize> in_features{};
  in_features[kOrigIdx] = 1.0f;

  for (int sym = 0; sym < kNumDihedralSymmetries; ++sym) {
    SCOPED_TRACE(sym);
    const auto [exp_row, exp_col] = kGolden[static_cast<std::size_t>(sym)];
    const std::size_t exp_idx =
        static_cast<std::size_t>(exp_row * game::kBoardSize + exp_col);
    std::array<float, kFeatureSize> out_features{};
    TransformFeatures(sym, in_features, out_features);
    EXPECT_FLOAT_EQ(out_features[exp_idx], 1.0f);

    std::array<float, kActions> sym_policy{};
    sym_policy[exp_idx] = 0.8f;
    sym_policy[static_cast<std::size_t>(game::kPassActionIndex)] = 0.2f;
    std::array<float, kActions> inv_policy{};
    InverseTransformPolicy(sym, sym_policy, inv_policy);
    EXPECT_FLOAT_EQ(inv_policy[kOrigIdx], 0.8f);
    EXPECT_FLOAT_EQ(
        inv_policy[static_cast<std::size_t>(game::kPassActionIndex)], 0.2f);
  }
}

TEST(SymmetryEvaluatorTest, AllEightSymmetriesRoundTripEveryBoardCell) {
  for (int sym = 0; sym < kNumDihedralSymmetries; ++sym) {
    SCOPED_TRACE(sym);
    for (int row = 0; row < game::kBoardSize; ++row) {
      for (int col = 0; col < game::kBoardSize; ++col) {
        const std::size_t orig_idx =
            static_cast<std::size_t>(row * game::kBoardSize + col);
        const auto [dst_row, dst_col] = ExpectedForwardPoint(sym, row, col);
        const std::size_t expected_idx =
            static_cast<std::size_t>(dst_row * game::kBoardSize + dst_col);

        std::array<float, kFeatureSize> in_features{};
        for (int ch = 0; ch < kNumSpatialChannels; ++ch) {
          in_features[static_cast<std::size_t>(ch) * kArea + orig_idx] =
              static_cast<float>(ch + 1);
        }
        for (int ch = kNumSpatialChannels; ch < game::kInputChannels; ++ch) {
          std::fill_n(in_features.data() + static_cast<std::size_t>(ch) * kArea,
                      kArea, static_cast<float>(ch) * 0.25f);
        }

        std::array<float, kFeatureSize> out_features{};
        TransformFeatures(sym, in_features, out_features);

        for (int ch = 0; ch < kNumSpatialChannels; ++ch) {
          const std::size_t base = static_cast<std::size_t>(ch) * kArea;
          EXPECT_FLOAT_EQ(out_features[base + expected_idx],
                          static_cast<float>(ch + 1));
          int nonzero = 0;
          for (std::size_t i = 0; i < kArea; ++i) {
            if (out_features[base + i] != 0.0f) {
              ++nonzero;
            }
          }
          EXPECT_EQ(nonzero, 1);
        }

        // Uniform channels 4..8 stay invariant.
        for (int ch = kNumSpatialChannels; ch < game::kInputChannels; ++ch) {
          const std::size_t base = static_cast<std::size_t>(ch) * kArea;
          const float expected_val = static_cast<float>(ch) * 0.25f;
          for (std::size_t i = 0; i < kArea; ++i) {
            EXPECT_FLOAT_EQ(out_features[base + i], expected_val);
          }
        }

        // Policy round-trip restores orig_idx and keeps pass/coupon invariant.
        std::array<float, kActions> sym_policy{};
        sym_policy[expected_idx] = 0.7f;
        sym_policy[static_cast<std::size_t>(game::kPassActionIndex)] = 0.2f;
        sym_policy[static_cast<std::size_t>(game::kCouponActionIndex)] = 0.1f;

        std::array<float, kActions> inv_policy{};
        InverseTransformPolicy(sym, sym_policy, inv_policy);
        EXPECT_FLOAT_EQ(inv_policy[orig_idx], 0.7f);
        EXPECT_FLOAT_EQ(
            inv_policy[static_cast<std::size_t>(game::kPassActionIndex)], 0.2f);
        EXPECT_FLOAT_EQ(
            inv_policy[static_cast<std::size_t>(game::kCouponActionIndex)],
            0.1f);
        int nonzero_board = 0;
        for (std::size_t i = 0; i < kArea; ++i) {
          if (inv_policy[i] != 0.0f) {
            ++nonzero_board;
          }
        }
        EXPECT_EQ(nonzero_board, 1);
      }
    }
  }
}

TEST(SymmetryEvaluatorTest, InPlaceTransformsAndInvalidArgsHandled) {
  std::array<float, kFeatureSize> features{};
  features[1 * game::kBoardSize + 2] = 1.0f;
  TransformFeatures(5, features, features);
  const auto [dst_row, dst_col] = ExpectedForwardPoint(5, 1, 2);
  EXPECT_FLOAT_EQ(
      features[static_cast<std::size_t>(dst_row * game::kBoardSize + dst_col)],
      1.0f);

  std::array<float, kActions> policy{};
  policy[static_cast<std::size_t>(dst_row * game::kBoardSize + dst_col)] = 0.9f;
  policy[static_cast<std::size_t>(game::kPassActionIndex)] = 0.1f;
  InverseTransformPolicy(5, policy, policy);
  EXPECT_FLOAT_EQ(policy[1 * game::kBoardSize + 2], 0.9f);
  EXPECT_FLOAT_EQ(policy[static_cast<std::size_t>(game::kPassActionIndex)],
                  0.1f);

  std::array<float, kFeatureSize> out_features{};
  EXPECT_THROW(TransformFeatures(-1, features, out_features),
               std::invalid_argument);
  EXPECT_THROW(TransformFeatures(8, features, out_features),
               std::invalid_argument);
  EXPECT_THROW(InverseTransformPolicy(-1, policy, policy),
               std::invalid_argument);
  EXPECT_THROW(InverseTransformPolicy(8, policy, policy),
               std::invalid_argument);
  std::vector<float> short_policy(10, 0.0f);
  EXPECT_THROW(InverseTransformPolicy(0, short_policy, policy),
               std::invalid_argument);
  EXPECT_THROW(InverseTransformPolicy(0, policy, short_policy),
               std::invalid_argument);
  EXPECT_THROW((void)SymmetryEvaluator(nullptr, SymmetryEvaluator::Mode::kNone),
               std::invalid_argument);
}

TEST(SymmetryEvaluatorTest,
     RandomModeIsDeterministicWithSeedAndRecoversPolicy) {
  game::GameState state(7.5f);
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 1, 3));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 6, 2));

  auto inner_a = std::make_shared<AsymmetricMockEvaluator>();
  auto inner_b = std::make_shared<AsymmetricMockEvaluator>();
  SymmetryEvaluator eval_a(inner_a, SymmetryEvaluator::Mode::kRandom,
                           /*seed=*/12345U);
  SymmetryEvaluator eval_b(inner_b, SymmetryEvaluator::Mode::kRandom,
                           /*seed=*/12345U);

  const std::size_t black_idx = 1 * game::kBoardSize + 3;
  const std::size_t white_idx = 6 * game::kBoardSize + 2;
  for (int i = 0; i < 16; ++i) {
    SCOPED_TRACE(i);
    const Evaluator::Evaluation res_a = eval_a.Evaluate(state);
    const Evaluator::Evaluation res_b = eval_b.Evaluate(state);
    EXPECT_EQ(res_a.policy, res_b.policy);
    EXPECT_FLOAT_EQ(res_a.value, res_b.value);
    EXPECT_FLOAT_EQ(res_a.score_mean, res_b.score_mean);
    EXPECT_FLOAT_EQ(res_a.policy[black_idx], 0.75f);
    EXPECT_FLOAT_EQ(res_a.policy[white_idx], 0.125f);
    EXPECT_FLOAT_EQ(
        res_a.policy[static_cast<std::size_t>(game::kPassActionIndex)], 0.075f);
    EXPECT_FLOAT_EQ(
        res_a.policy[static_cast<std::size_t>(game::kCouponActionIndex)],
        0.05f);
  }
}

TEST(SymmetryEvaluatorTest, AverageModeAveragesAllEightAndBatchesCleanly) {
  game::GameState state(7.5f);
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 1, 2));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 5, 7));

  std::atomic<int> forward_calls{0};
  std::vector<int> batch_sizes;
  auto batch_inner = std::make_shared<BatchingEvaluator>(
      [&forward_calls, &batch_sizes](
          float* const input, const int batch_size,
          std::vector<Evaluator::Evaluation>* const outputs) {
        forward_calls.fetch_add(1);
        batch_sizes.push_back(batch_size);
        AsymmetricMockEvaluator mock;
        for (int i = 0; i < batch_size; ++i) {
          const float* const slot =
              input + static_cast<std::size_t>(i) * kFeatureSize;
          outputs->push_back(mock.EvaluateFeatures(
              std::span<const float, kFeatureSize>(slot, kFeatureSize)));
        }
      },
      /*max_batch_size=*/kNumDihedralSymmetries, std::chrono::hours(1));

  SymmetryEvaluator avg_eval(batch_inner, SymmetryEvaluator::Mode::kAverage);
  const Evaluator::Evaluation avg = avg_eval.Evaluate(state);

  // All 8 symmetries run in one forward call with no timeout wait.
  EXPECT_EQ(forward_calls.load(), 1);
  ASSERT_EQ(batch_sizes.size(), 1U);
  EXPECT_EQ(batch_sizes[0], kNumDihedralSymmetries);

  const std::size_t black_idx = 1 * game::kBoardSize + 2;
  const std::size_t white_idx = 5 * game::kBoardSize + 7;
  EXPECT_NEAR(avg.policy[black_idx], 0.75f, 1e-6f);
  EXPECT_NEAR(avg.policy[white_idx], 0.125f, 1e-6f);
  EXPECT_NEAR(avg.policy[static_cast<std::size_t>(game::kPassActionIndex)],
              0.075f, 1e-6f);
  EXPECT_NEAR(avg.policy[static_cast<std::size_t>(game::kCouponActionIndex)],
              0.05f, 1e-6f);

  double expected_value_sum = 0.0;
  double expected_score_sum = 0.0;
  for (int sym = 0; sym < kNumDihedralSymmetries; ++sym) {
    const auto [dst_row, dst_col] = ExpectedForwardPoint(sym, 1, 2);
    const int sym_idx = dst_row * game::kBoardSize + dst_col;
    expected_value_sum +=
        static_cast<double>(sym_idx) / static_cast<double>(kArea);
    expected_score_sum += static_cast<double>(sym_idx) * 0.05;
  }
  EXPECT_NEAR(avg.value, static_cast<float>(expected_value_sum / 8.0), 1e-5f);
  EXPECT_NEAR(avg.score_mean, static_cast<float>(expected_score_sum / 8.0),
              1e-5f);

  // Terminal states delegate straight to inner evaluator.
  game::GameState terminal(7.5f);
  terminal.move(game::Action(game::Color::kBlack, game::ActionType::kPass));
  terminal.move(game::Action(game::Color::kWhite, game::ActionType::kPass));
  const Evaluator::Evaluation term_eval = avg_eval.Evaluate(terminal);
  EXPECT_TRUE(term_eval.policy.empty());
  EXPECT_FLOAT_EQ(term_eval.value, -1.0f);
}

TEST(SymmetryEvaluatorTest, ConcurrentRandomAndAverageAreThreadSafe) {
  game::GameState state(7.5f);
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 2, 3));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 7, 1));

  auto inner = std::make_shared<AsymmetricMockEvaluator>();
  SymmetryEvaluator random_eval(inner, SymmetryEvaluator::Mode::kRandom,
                                /*seed=*/99U);
  SymmetryEvaluator avg_eval(inner, SymmetryEvaluator::Mode::kAverage);

  constexpr int kThreads = 6;
  constexpr int kIters = 25;
  std::atomic<int> failures{0};
  std::vector<std::thread> workers;
  const std::size_t black_idx = 2 * game::kBoardSize + 3;
  for (int t = 0; t < kThreads; ++t) {
    workers.push_back(
        std::thread([&random_eval, &avg_eval, &state, &failures, t, black_idx] {
          for (int i = 0; i < kIters; ++i) {
            const Evaluator::Evaluation res = ((t + i) % 2 == 0)
                                                  ? random_eval.Evaluate(state)
                                                  : avg_eval.Evaluate(state);
            if (res.policy.size() != kActions ||
                std::abs(res.policy[black_idx] - 0.75f) > 1e-5f) {
              failures.fetch_add(1);
            }
          }
        }));
  }
  for (std::thread& worker : workers) {
    worker.join();
  }
  EXPECT_EQ(failures.load(), 0);
}

TEST(SymmetryEvaluatorTest, ParseSymmetryModeHandlesValidAndInvalidStrings) {
  EXPECT_EQ(ParseSymmetryMode("none"), SymmetryEvaluator::Mode::kNone);
  EXPECT_EQ(ParseSymmetryMode("random"), SymmetryEvaluator::Mode::kRandom);
  EXPECT_EQ(ParseSymmetryMode("average"), SymmetryEvaluator::Mode::kAverage);
  EXPECT_FALSE(ParseSymmetryMode("").has_value());
  EXPECT_FALSE(ParseSymmetryMode("NONE").has_value());
  EXPECT_FALSE(ParseSymmetryMode("d4").has_value());
}

}  // namespace
