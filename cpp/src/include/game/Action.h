#ifndef ROOST_GAME_ACTION_H_
#define ROOST_GAME_ACTION_H_

#include <string>

#include "game/game_defs.h"

namespace game {

enum class ActionType { kPlay, kPass, kResign };

class Action {
 public:
  // Action indexes go from 0 to kBoardSize * kBoardSize + 1.
  Action(Color color, int index);
  Action(Color color, ActionType action_type, int x = 0, int y = 0);

  [[nodiscard]] Color get_color() const;
  [[nodiscard]] ActionType get_type() const;
  [[nodiscard]] int get_x() const;
  [[nodiscard]] int get_y() const;
  [[nodiscard]] int get_index() const;
  [[nodiscard]] std::string to_string() const;
  [[nodiscard]] std::string to_gtp_string() const;
  [[nodiscard]] std::string to_sgf_string() const;

  // Creates an action from a GTP play command.
  static Action from_action(const std::string& s);

 private:
  // Internally represented by a signed integer from 1 to kBoardSize^2 + 2
  // (positive for Black, negative for White). Moves 1..kBoardSize^2 are plays;
  // kBoardSize^2 + 1 is pass; kBoardSize^2 + 2 is resign.
  int value_;
};

}  // namespace game

#endif  // ROOST_GAME_ACTION_H_
