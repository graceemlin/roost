#include "game/Action.h"

#include <cassert>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "game/game_defs.h"

namespace game {

Action::Action(Color color, int index) {
  assert(color != Color::kEmpty);
  assert(0 <= index && index <= kBoardSize * kBoardSize + 1);
  value_ = index + 1;
  value_ *= (color == Color::kBlack ? 1 : -1);
}

Action::Action(Color color, ActionType action_type, int x, int y) {
  assert(color != Color::kEmpty);
  assert(0 <= x && x < kBoardSize && 0 <= y && y < kBoardSize);
  switch (action_type) {
    case ActionType::kPlay:
      value_ = x * kBoardSize + y + 1;
      break;
    case ActionType::kPass:
      value_ = kBoardSize * kBoardSize + 1;
      break;
    case ActionType::kResign:
      value_ = kBoardSize * kBoardSize + 2;
      break;
  }
  value_ *= (color == Color::kBlack ? 1 : -1);
}

Color Action::get_color() const {
  return value_ > 0 ? Color::kBlack : Color::kWhite;
}

ActionType Action::get_type() const {
  switch (value_ > 0 ? value_ : -value_) {
    case kBoardSize* kBoardSize + 1:
      return ActionType::kPass;
    case kBoardSize* kBoardSize + 2:
      return ActionType::kResign;
    default:
      return ActionType::kPlay;
  }
}

int Action::get_x() const {
  assert((std::abs(value_) - 1) < kBoardSize * kBoardSize);
  return (std::abs(value_) - 1) / kBoardSize;
}

int Action::get_y() const {
  assert((std::abs(value_) - 1) < kBoardSize * kBoardSize);
  return (std::abs(value_) - 1) % kBoardSize;
}

int Action::get_index() const { return std::abs(value_) - 1; }

std::string Action::to_string() const {
  switch (get_type()) {
    case ActionType::kPass:
      return "PASS";
    case ActionType::kResign:
      return "RESIGN";
    case ActionType::kPlay:
      return std::string("PLAY ") +
             (get_color() == Color::kBlack ? "B " : "W ") +
             static_cast<char>('A' + get_x()) +
             static_cast<char>('1' + get_y());
  }
  return {};
}

std::string Action::to_gtp_string() const {
  switch (get_type()) {
    case ActionType::kPass:
      return "= PASS\n";
    case ActionType::kResign:
      return "= RESIGN\n";
    case ActionType::kPlay: {
      std::string ret = "= ";
      // GTP skips 'I' in column coordinates.
      ret += static_cast<char>('A' + get_y() + (get_y() >= 8));
      ret += static_cast<char>('9' - get_x());
      return ret + "\n";
    }
  }
  return {};
}

std::string Action::to_sgf_string() const {
  if (get_type() == ActionType::kResign) {
    return {};
  }
  std::string return_string = (get_color() == Color::kBlack ? ";B[" : ";W[");
  if (get_type() == ActionType::kPlay) {
    return_string += static_cast<char>('a' + get_x());
    return_string += static_cast<char>('a' + get_y());
  }
  return_string += "]";
  return return_string;
}

Action Action::from_action(const std::string& s) {
  if (s.size() < 9) {
    throw std::invalid_argument("Invalid action: " + s);
  }
  const Color c = (s[5] == 'b' ? Color::kBlack : Color::kWhite);
  if (s[7] < 'p') {
    return {c, ActionType::kPlay, '9' - s[8],
            (s[7] < 'j') ? s[7] - 'a' : s[7] - 'b'};
  }
  if (s.substr(7, 4) == "pass") {
    return {c, ActionType::kPass};
  }
  return {c, ActionType::kResign};
}

}  // namespace game
