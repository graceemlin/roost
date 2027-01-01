#ifndef ROOST_GAME_GAMESTATE_H_
#define ROOST_GAME_GAMESTATE_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>

#include "game/Action.h"
#include "game/game_defs.h"
#include "utils/Zobrist.h"

namespace game {

class GameState {
 public:
  explicit GameState(float komi = 7.5f, CouponConfig coupon_config = {},
                     const std::shared_ptr<Zobrist>& zobrist = nullptr);
  GameState(float komi, const std::shared_ptr<Zobrist>& zobrist);

  // Gets the player to move; undefined behavior if the game is done.
  [[nodiscard]] Color get_turn() const;
  [[nodiscard]] int get_num_turns() const;
  [[nodiscard]] const Color* get_board(int i) const;
  [[nodiscard]] float get_komi() const;
  [[nodiscard]] float get_top_coupon() const;
  [[nodiscard]] float get_coupon_step() const;
  [[nodiscard]] int get_remaining_coupons() const;
  [[nodiscard]] float get_coupon_score_diff() const;
  [[nodiscard]] std::pair<int, int> get_ko_point() const;
  [[nodiscard]] int get_passes() const;
  [[nodiscard]] bool done() const;
  // Gets the winner if the game is done; undefined behavior otherwise.
  [[nodiscard]] Color winner() const;
  // Returns current score (area_diff + coupon_score_diff - komi).
  [[nodiscard]] float score() const;
  // Always returns false if the game is done.
  [[nodiscard]] bool is_legal_action(Action action) const;
  // Returns an empty span when done; otherwise lists all legal action indexes
  // without RESIGN. Non-terminal states keep PASS or COUPON legal.
  [[nodiscard]] std::span<const int> get_legal_action_indexes() const;
  void move(Action action);
  [[nodiscard]] std::size_t hash() const;
  [[nodiscard]] bool operator==(const GameState& other) const;
  [[nodiscard]] std::string to_string() const;

 private:
  [[nodiscard]] const Zobrist& ZobristTable() const;
  void ShiftBoardHistory();
  void SetWinnerFromScore();
  void DfsScore(int x, int y, Color opposite_color,
                bool reachable[][kBoardSize]) const;
  void UpdateLibertiesAtHead(int head);
  void UfMake(int idx);
  int UfFind(int idx);
  void UfUnion(int idx1, int idx2);
  void UfDelete(int idx);

  // boards_[0] is the most recent board, followed by boards_[1], etc.
  std::array<std::array<Color, kNumBoardPoints>, kGameHistoryLen> boards_{};
  Color turn_ = Color::kBlack;
  Color winner_ = Color::kEmpty;
  float komi_ = 7.5f;
  float top_coupon_ = 0.0f;
  float coupon_step_ = 0.0f;
  int remaining_coupons_ = 0;
  float coupon_score_diff_ = 0.0f;
  std::pair<int, int> ko_point_{-1, -1};
  std::size_t board_hash_ = 0;
  unsigned int turns_ = 0;
  unsigned int passes_ = 0;
  bool done_ = false;
  std::array<std::int8_t, kNumBoardPoints> uf_parent_{};
  std::array<std::int8_t, kNumBoardPoints> chain_next_{};
  std::array<std::int8_t, kNumBoardPoints> chain_size_{};
  std::array<std::int8_t, kNumBoardPoints> liberties_{};
  // First legal_action_count_ entries are valid; 0 when done_ is true.
  std::array<int, kNumActions> legal_action_idxes_{};
  int legal_action_count_ = 0;
  std::shared_ptr<Zobrist> custom_zobrist_;
};

}  // namespace game

template <>
struct std::hash<game::GameState> {
  std::size_t operator()(const game::GameState& g) const { return g.hash(); }
};

template <>
struct std::equal_to<game::GameState> {
  bool operator()(const game::GameState& lhs,
                  const game::GameState& rhs) const {
    return lhs == rhs;
  }
};

#endif  // ROOST_GAME_GAMESTATE_H_
