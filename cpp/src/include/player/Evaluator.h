#ifndef ROOST_PLAYER_EVALUATOR_H_
#define ROOST_PLAYER_EVALUATOR_H_

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "game/GameState.h"
#include "game/game_defs.h"

inline constexpr std::size_t kFeatureSize =
    static_cast<std::size_t>(game::kInputChannels) *
    static_cast<std::size_t>(game::kNumBoardPoints);

// Encodes a non-terminal GameState into a row-major float32 buffer of shape
// [kInputChannels, kBoardSize, kBoardSize] (9 x 9 x 9 = 729 floats).
//
// Channel layout (canonical across C++ and Python):
//   0: Current player stones at t (1.0 / 0.0)
//   1: Opponent stones at t (1.0 / 0.0)
//   2: Current player stones at t - 1 (1.0 / 0.0)
//   3: Opponent stones at t - 1 (1.0 / 0.0)
//   4: Turn color (1.0 if Black to move, 0.0 if White)
//   5: top_coupon / kCouponScale if remaining_coupons > 0 else 0.0
//   6: coupon_step / kCouponScale if remaining_coupons > 0 else 0.0
//   7: 1.0 if remaining_coupons > 0 else 0.0
//   8: clip((coupon_score_diff - komi) / kScoreScale, -3.0, 3.0) (Black view)
inline void EncodeFeatures(const game::GameState& state, float* out) {
  if (out == nullptr) {
    throw std::invalid_argument("EncodeFeatures output buffer is null");
  }
  if (state.done()) {
    throw std::invalid_argument("EncodeFeatures called on finished GameState");
  }

  constexpr std::size_t kArea = static_cast<std::size_t>(game::kNumBoardPoints);
  std::fill_n(out, kFeatureSize, 0.0f);

  const game::Color cur = state.get_turn();
  const game::Color opp = game::opposite(cur);
  const game::Color* cur_board = state.get_board(0);
  const game::Color* prev_board = state.get_board(1);

  for (std::size_t i = 0; i < kArea; ++i) {
    if (cur_board[i] == cur) {
      out[i] = 1.0f;
    } else if (cur_board[i] == opp) {
      out[kArea + i] = 1.0f;
    }
    if (prev_board[i] == cur) {
      out[2 * kArea + i] = 1.0f;
    } else if (prev_board[i] == opp) {
      out[3 * kArea + i] = 1.0f;
    }
  }

  const float turn_plane = (cur == game::Color::kBlack) ? 1.0f : 0.0f;
  const bool has_coupons = state.get_remaining_coupons() > 0;
  const float top_plane =
      has_coupons ? (state.get_top_coupon() / game::kCouponScale) : 0.0f;
  const float step_plane =
      has_coupons ? (state.get_coupon_step() / game::kCouponScale) : 0.0f;
  const float active_plane = has_coupons ? 1.0f : 0.0f;
  const float raw_lead =
      (state.get_coupon_score_diff() - state.get_komi()) / game::kScoreScale;
  const float lead_plane =
      std::clamp(raw_lead, -game::kScoreClipLimit, game::kScoreClipLimit);

  std::fill_n(out + 4 * kArea, kArea, turn_plane);
  std::fill_n(out + 5 * kArea, kArea, top_plane);
  std::fill_n(out + 6 * kArea, kArea, step_plane);
  std::fill_n(out + 7 * kArea, kArea, active_plane);
  std::fill_n(out + 8 * kArea, kArea, lead_plane);
}

class Evaluator {
 public:
  enum class Precision {
    kFloat32,
    kFloat16,
  };

  static constexpr int kDefaultMaxBatchSize = 16;
  static constexpr std::chrono::milliseconds kDefaultBatchTimeout{1};

  struct Options {
    int max_batch_size = kDefaultMaxBatchSize;
    std::chrono::nanoseconds timeout = kDefaultBatchTimeout;
    Precision precision = Precision::kFloat32;
  };

  static void ValidateOptions(const Options options,
                              const std::string_view owner) {
    if (options.max_batch_size <= 0) {
      throw std::invalid_argument(std::string(owner) +
                                  " max_batch_size must be > 0");
    }
    if (options.timeout < std::chrono::nanoseconds::zero()) {
      throw std::invalid_argument(std::string(owner) + " timeout must be >= 0");
    }
  }

  struct Evaluation {
    Evaluation(std::vector<float> policy_in, float value_in,
               float score_mean_in = 0.0f)
        : policy(std::move(policy_in)),
          value(value_in),
          score_mean(score_mean_in) {}

    // Length equals game::kNumActions (83); MCTS filters out illegal actions.
    std::vector<float> policy;
    // Win/loss value in [-1, 1] (+1 Black win, -1 White win).
    float value;
    // Predicted normalized remaining score
    // (final_score - (current_coupon_score_diff - komi)) / game::kScoreScale
    // (= (final_area_diff + future_coupon_diff) / game::kScoreScale) from
    // Black's perspective.
    float score_mean;
  };

  virtual ~Evaluator() = default;
  virtual Evaluation Evaluate(const game::GameState& state) = 0;

  virtual Evaluation EvaluateFeatures(
      std::span<const float, kFeatureSize> /*features*/) {
    throw std::logic_error("EvaluateFeatures is not supported");
  }

  virtual std::vector<Evaluation> EvaluateFeaturesBatch(
      std::span<const float> flat_features, int count) {
    if (count < 0 || flat_features.size() !=
                         static_cast<std::size_t>(count) * kFeatureSize) {
      throw std::invalid_argument(
          "EvaluateFeaturesBatch feature buffer size mismatch");
    }
    std::vector<Evaluation> results;
    results.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
      const float* const slot =
          flat_features.data() + static_cast<std::size_t>(i) * kFeatureSize;
      results.push_back(EvaluateFeatures(
          std::span<const float, kFeatureSize>(slot, kFeatureSize)));
    }
    return results;
  }
};

#endif  // ROOST_PLAYER_EVALUATOR_H_
