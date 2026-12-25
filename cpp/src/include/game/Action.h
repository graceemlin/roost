#ifndef ROOST_GAME_ACTION_H_
#define ROOST_GAME_ACTION_H_

#include <cstdint>
#include <string>

#include "game/game_defs.h"

namespace game {

enum class ActionType : std::uint8_t { kPlay, kPass, kCoupon, kResign };

class Action {
 public:
  // Action indexes go from 0 to kResignActionIndex (0..80 plays, 81 pass,
  // 82 coupon, 83 resign).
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

  // Creates an action from a GTP play command (e.g. "play b d4",
  // "play w coupon", "play b pass").
  static Action from_action(const std::string& s);

 private:
  // Internally represented by a signed integer from 1 to kResignActionIndex + 1
  // (positive for Black, negative for White). Moves 1..81 are plays; 82 is
  // pass; 83 is coupon; 84 is resign.
  int value_ = 0;
};

}  // namespace game

#endif  // ROOST_GAME_ACTION_H_
