#ifndef ROOST_GAME_GAME_DEFS_H_
#define ROOST_GAME_GAME_DEFS_H_

#include <stdexcept>

namespace game {

inline constexpr int kBoardSize = 9;
inline constexpr int kGameHistoryLen = 8;
inline constexpr int kMaxGameLength = 2 * kBoardSize * kBoardSize + 1;

// Cardinal neighbor offsets for grid traversal.
inline constexpr int kNeighbors[4][2] = {{-1, 0}, {1, 0}, {0, 1}, {0, -1}};

// Values allow quick zero-initialization of empty boards via memset/fill.
enum class Color { kEmpty = 0, kBlack = 1, kWhite = -1 };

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
