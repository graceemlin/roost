#ifndef ROOST_GAME_GAME_DEFS_H_
#define ROOST_GAME_GAME_DEFS_H_

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace game {

inline constexpr int kBoardSize = 9;
inline constexpr int kNumBoardPoints = kBoardSize * kBoardSize;
inline constexpr int kPassActionIndex = kNumBoardPoints;
inline constexpr int kCouponActionIndex = kNumBoardPoints + 1;
inline constexpr int kNumActions = kNumBoardPoints + 2;
inline constexpr int kResignActionIndex = kNumBoardPoints + 2;

inline constexpr int kGameHistoryLen = 8;
inline constexpr int kMaxCoupons = 64;
inline constexpr int kMaxGameLength = 2 * kNumBoardPoints + kMaxCoupons + 1;

inline constexpr int kInputChannels = 9;
inline constexpr float kCouponScale = 15.0f;
inline constexpr float kScoreScale = 20.0f;
inline constexpr float kScoreClipLimit = 3.0f;
inline constexpr float kScoreWinEps = 1e-4f;
inline constexpr float kMaxConfigMagnitude = 1e6f;

// Cardinal neighbor offsets for grid traversal.
inline constexpr int kNeighbors[4][2] = {{-1, 0}, {1, 0}, {0, 1}, {0, -1}};

// Values allow quick zero-initialization of empty boards via memset/fill.
enum class Color : std::int8_t { kEmpty = 0, kBlack = 1, kWhite = -1 };

// Parameterized arithmetic coupon stack for Environmental Go.
struct CouponConfig {
  float top_coupon = 0.0f;   // Face value of top coupon (>= 0).
  float coupon_step = 0.5f;  // Decrement per taken coupon (>= 0).
  int num_coupons = 0;       // Initial count in [0, kMaxCoupons].
};

inline std::int64_t QuantizeMillis(float value) {
  return static_cast<std::int64_t>(
      std::llround(static_cast<double>(value) * 1000.0));
}

inline Color opposite(Color c) {
  if (c == Color::kBlack) {
    return Color::kWhite;
  }
  if (c == Color::kWhite) {
    return Color::kBlack;
  }
  throw std::invalid_argument("opposite called on empty color");
}

}  // namespace game

#endif  // ROOST_GAME_GAME_DEFS_H_
