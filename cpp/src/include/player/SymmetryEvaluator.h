#ifndef ROOST_PLAYER_SYMMETRYEVALUATOR_H_
#define ROOST_PLAYER_SYMMETRYEVALUATOR_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "game/GameState.h"
#include "game/game_defs.h"
#include "player/Evaluator.h"

inline constexpr int kNumDihedralSymmetries = 8;
inline constexpr int kNumSpatialChannels = 4;

namespace symmetry_detail {

constexpr std::size_t ForwardPointIndex(const int sym, const int row,
                                        const int col) {
  constexpr int kMaxCoord = game::kBoardSize - 1;
  int dst_row = row;
  int dst_col = col;
  switch (sym % 4) {
    case 0:
      break;
    case 1:
      dst_row = kMaxCoord - col;
      dst_col = row;
      break;
    case 2:
      dst_row = kMaxCoord - row;
      dst_col = kMaxCoord - col;
      break;
    case 3:
      dst_row = col;
      dst_col = kMaxCoord - row;
      break;
  }
  if (sym >= 4) {
    dst_col = kMaxCoord - dst_col;
  }
  return static_cast<std::size_t>(dst_row * game::kBoardSize + dst_col);
}

inline bool BuffersOverlap(const float* const a, const std::size_t a_len,
                           const float* const b, const std::size_t b_len) {
  constexpr std::less<const float*> kLess{};
  return kLess(a, b + b_len) && kLess(b, a + a_len);
}

}  // namespace symmetry_detail

// Applies dihedral transform sym in [0, 7] to spatial channels 0..3 and copies
// uniform channels 4..8 unchanged. Matches rot90(k=sym%4) + flip(sym>=4).
inline void TransformFeatures(const int sym,
                              const std::span<const float, kFeatureSize> in,
                              const std::span<float, kFeatureSize> out) {
  if (sym < 0 || sym >= kNumDihedralSymmetries) {
    throw std::invalid_argument("Symmetry index must be in [0, 7]");
  }
  std::array<float, kFeatureSize> copy_buf{};
  const float* src = in.data();
  if (symmetry_detail::BuffersOverlap(in.data(), kFeatureSize, out.data(),
                                      kFeatureSize)) {
    std::copy_n(in.data(), kFeatureSize, copy_buf.data());
    src = copy_buf.data();
  }

  constexpr std::size_t kArea = static_cast<std::size_t>(game::kNumBoardPoints);
  for (int ch = 0; ch < kNumSpatialChannels; ++ch) {
    const std::size_t base = static_cast<std::size_t>(ch) * kArea;
    for (int row = 0; row < game::kBoardSize; ++row) {
      for (int col = 0; col < game::kBoardSize; ++col) {
        const std::size_t src_idx =
            static_cast<std::size_t>(row * game::kBoardSize + col);
        const std::size_t dst_idx =
            symmetry_detail::ForwardPointIndex(sym, row, col);
        out[base + dst_idx] = src[base + src_idx];
      }
    }
  }
  constexpr std::size_t kSpatialFloats =
      static_cast<std::size_t>(kNumSpatialChannels) * kArea;
  std::copy_n(src + kSpatialFloats, kFeatureSize - kSpatialFloats,
              out.data() + kSpatialFloats);
}

// Inverts dihedral transform sym in [0, 7] on board policy entries 0..80 and
// copies pass (81) and coupon (82) entries unchanged.
inline void InverseTransformPolicy(const int sym,
                                   const std::span<const float> in,
                                   const std::span<float> out) {
  if (sym < 0 || sym >= kNumDihedralSymmetries) {
    throw std::invalid_argument("Symmetry index must be in [0, 7]");
  }
  constexpr std::size_t kActions = static_cast<std::size_t>(game::kNumActions);
  if (in.size() != kActions || out.size() != kActions) {
    throw std::invalid_argument("Policy span size must equal kNumActions");
  }
  std::array<float, kActions> copy_buf{};
  const float* src = in.data();
  if (symmetry_detail::BuffersOverlap(in.data(), kActions, out.data(),
                                      kActions)) {
    std::copy_n(in.data(), kActions, copy_buf.data());
    src = copy_buf.data();
  }

  for (int row = 0; row < game::kBoardSize; ++row) {
    for (int col = 0; col < game::kBoardSize; ++col) {
      const std::size_t orig_idx =
          static_cast<std::size_t>(row * game::kBoardSize + col);
      const std::size_t sym_idx =
          symmetry_detail::ForwardPointIndex(sym, row, col);
      out[orig_idx] = src[sym_idx];
    }
  }
  out[static_cast<std::size_t>(game::kPassActionIndex)] =
      src[static_cast<std::size_t>(game::kPassActionIndex)];
  out[static_cast<std::size_t>(game::kCouponActionIndex)] =
      src[static_cast<std::size_t>(game::kCouponActionIndex)];
}

// Wraps an Evaluator with random or 8-way averaged D4 board symmetry.
// Safe for concurrent Evaluate and EvaluateFeatures calls.
class SymmetryEvaluator : public Evaluator {
 public:
  enum class Mode {
    kNone,
    kRandom,
    kAverage,
  };

  explicit SymmetryEvaluator(
      std::shared_ptr<Evaluator> inner, const Mode mode,
      const std::optional<std::uint32_t> seed = std::nullopt)
      : inner_(std::move(inner)),
        mode_(mode),
        rng_(seed.has_value() ? *seed : std::random_device{}()) {
    if (inner_ == nullptr) {
      throw std::invalid_argument("SymmetryEvaluator inner must not be null");
    }
  }

  Evaluation Evaluate(const game::GameState& state) override {
    if (mode_ == Mode::kNone || state.done()) {
      return inner_->Evaluate(state);
    }
    std::array<float, kFeatureSize> encoded{};
    EncodeFeatures(state, encoded.data());
    return EvaluateFeatures(encoded);
  }

  Evaluation EvaluateFeatures(
      std::span<const float, kFeatureSize> features) override {
    if (mode_ == Mode::kNone) {
      return inner_->EvaluateFeatures(features);
    }
    if (mode_ == Mode::kRandom) {
      const int sym = NextSymmetry();
      std::array<float, kFeatureSize> transformed{};
      TransformFeatures(sym, features, transformed);
      const Evaluation raw = inner_->EvaluateFeatures(transformed);
      std::vector<float> policy(static_cast<std::size_t>(game::kNumActions),
                                0.0f);
      InverseTransformPolicy(sym, raw.policy, policy);
      return {std::move(policy), raw.value, raw.score_mean};
    }

    std::array<float,
               static_cast<std::size_t>(kNumDihedralSymmetries) * kFeatureSize>
        batch_features{};
    for (int sym = 0; sym < kNumDihedralSymmetries; ++sym) {
      float* const slot =
          batch_features.data() + static_cast<std::size_t>(sym) * kFeatureSize;
      TransformFeatures(sym, features,
                        std::span<float, kFeatureSize>(slot, kFeatureSize));
    }
    // Calls EvaluateFeaturesBatch directly in one batch of 8, so N concurrent
    // search threads run N serial batches of 8 and skip the cross-thread queue.
    const std::vector<Evaluation> evals =
        inner_->EvaluateFeaturesBatch(batch_features, kNumDihedralSymmetries);
    if (evals.size() != static_cast<std::size_t>(kNumDihedralSymmetries)) {
      throw std::runtime_error(
          "SymmetryEvaluator expected 8 evaluations from batch");
    }

    constexpr std::size_t kActions =
        static_cast<std::size_t>(game::kNumActions);
    std::vector<float> avg_policy(kActions, 0.0f);
    std::array<float, kActions> inv_policy{};
    double sum_value = 0.0;
    double sum_score = 0.0;
    for (int sym = 0; sym < kNumDihedralSymmetries; ++sym) {
      const Evaluation& eval = evals[static_cast<std::size_t>(sym)];
      InverseTransformPolicy(sym, eval.policy, inv_policy);
      for (std::size_t i = 0; i < kActions; ++i) {
        avg_policy[i] += inv_policy[i];
      }
      sum_value += static_cast<double>(eval.value);
      sum_score += static_cast<double>(eval.score_mean);
    }
    constexpr float kInvCount =
        1.0f / static_cast<float>(kNumDihedralSymmetries);
    for (float& prob : avg_policy) {
      prob *= kInvCount;
    }
    return {std::move(avg_policy),
            static_cast<float>(sum_value / kNumDihedralSymmetries),
            static_cast<float>(sum_score / kNumDihedralSymmetries)};
  }

 private:
  int NextSymmetry() const {
    const std::lock_guard<std::mutex> lock(rng_mtx_);
    std::uniform_int_distribution<int> dist(0, kNumDihedralSymmetries - 1);
    return dist(rng_);
  }

  std::shared_ptr<Evaluator> inner_;
  Mode mode_ = Mode::kNone;
  mutable std::mutex rng_mtx_;
  mutable std::mt19937 rng_;
};

inline std::optional<SymmetryEvaluator::Mode> ParseSymmetryMode(
    const std::string_view text) {
  if (text == "none") {
    return SymmetryEvaluator::Mode::kNone;
  }
  if (text == "random") {
    return SymmetryEvaluator::Mode::kRandom;
  }
  if (text == "average") {
    return SymmetryEvaluator::Mode::kAverage;
  }
  return std::nullopt;
}

#endif  // ROOST_PLAYER_SYMMETRYEVALUATOR_H_
