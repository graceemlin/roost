#include "player/SymmetryEvaluator.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <span>
#include <stdexcept>

#include "game/game_defs.h"
#include "player/Evaluator.h"

namespace {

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

bool BuffersOverlap(const float* const a, const std::size_t a_len,
                    const float* const b, const std::size_t b_len) {
  constexpr std::less<const float*> kLess{};
  return kLess(a, b + b_len) && kLess(b, a + a_len);
}

}  // namespace

void TransformFeatures(const int sym,
                       const std::span<const float, kFeatureSize> in,
                       const std::span<float, kFeatureSize> out) {
  if (sym < 0 || sym >= kNumDihedralSymmetries) {
    throw std::invalid_argument("Symmetry index must be in [0, 7]");
  }
  std::array<float, kFeatureSize> copy_buf{};
  const float* src = in.data();
  if (BuffersOverlap(in.data(), kFeatureSize, out.data(), kFeatureSize)) {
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
        const std::size_t dst_idx = ForwardPointIndex(sym, row, col);
        out[base + dst_idx] = src[base + src_idx];
      }
    }
  }
  constexpr std::size_t kSpatialFloats =
      static_cast<std::size_t>(kNumSpatialChannels) * kArea;
  std::copy_n(src + kSpatialFloats, kFeatureSize - kSpatialFloats,
              out.data() + kSpatialFloats);
}

void InverseTransformPolicy(const int sym, const std::span<const float> in,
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
  if (BuffersOverlap(in.data(), kActions, out.data(), kActions)) {
    std::copy_n(in.data(), kActions, copy_buf.data());
    src = copy_buf.data();
  }

  for (int row = 0; row < game::kBoardSize; ++row) {
    for (int col = 0; col < game::kBoardSize; ++col) {
      const std::size_t orig_idx =
          static_cast<std::size_t>(row * game::kBoardSize + col);
      const std::size_t sym_idx = ForwardPointIndex(sym, row, col);
      out[orig_idx] = src[sym_idx];
    }
  }
  out[static_cast<std::size_t>(game::kPassActionIndex)] =
      src[static_cast<std::size_t>(game::kPassActionIndex)];
  out[static_cast<std::size_t>(game::kCouponActionIndex)] =
      src[static_cast<std::size_t>(game::kCouponActionIndex)];
}
