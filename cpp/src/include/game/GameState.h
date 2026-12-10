#ifndef ROOST_GAME_GAMESTATE_H_
#define ROOST_GAME_GAMESTATE_H_

#include <cstddef>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "game/Action.h"
#include "game/game_defs.h"
#include "utils/Zobrist.h"

namespace game {

class GameState {
 public:
  explicit GameState(float komi = 7.5f,
                     const std::shared_ptr<Zobrist>& zobrist = nullptr);

  // Gets the player to move; undefined behavior if the game is done.
  [[nodiscard]] Color get_turn() const;
  [[nodiscard]] int get_num_turns() const;
  [[nodiscard]] const Color* get_board(int i) const;
  [[nodiscard]] float get_komi() const;
  [[nodiscard]] bool done() const;
  // Gets the winner if the game is done; undefined behavior otherwise.
  [[nodiscard]] Color winner() const;
  // Returns current score if the game were to finish now.
  [[nodiscard]] float score() const;
  // Always returns false if the game is done.
  [[nodiscard]] bool is_legal_action(Action action) const;
  // Returns nullptr if done; otherwise lists all legal action indices
  // excluding RESIGN.
  [[nodiscard]] const std::vector<int>* get_legal_action_indexes() const;
  void move(Action action);
  [[nodiscard]] std::size_t hash() const;
  [[nodiscard]] std::string to_string() const;

 private:
  void dfs_score_(int x, int y, Color opposite_color,
                  bool reachable[][kBoardSize]) const;
  void update_liberties_at_head_(int x, int y);
  void uf_make_(int x, int y);
  std::pair<int, int> uf_find_(int x, int y);
  void uf_union_(int x1, int y1, int x2, int y2);
  void uf_delete_(int x1, int y1);

  // boards_[0] is the most recent board, followed by boards_[1], etc.
  Color boards_[kGameHistoryLen][kBoardSize][kBoardSize];
  Color turn_;
  Color winner_;
  float komi_;
  std::size_t hash_;
  unsigned int turns_;
  unsigned int passes_;
  bool done_;
  std::pair<int, int> uf_chains_[kBoardSize][kBoardSize];
  std::set<std::pair<int, int>> chain_lists_[kBoardSize][kBoardSize];
  int liberties_[kBoardSize][kBoardSize];
  // Valid unless done_ is true.
  std::vector<int> legal_action_idxes_;
  std::shared_ptr<Zobrist> zobrist_;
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
    return lhs.hash() == rhs.hash() && *(lhs.get_legal_action_indexes()) ==
                                           *(rhs.get_legal_action_indexes());
  }
};

#endif  // ROOST_GAME_GAMESTATE_H_
