#include "game/Action.h"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>

#include "game/game_defs.h"

namespace game {

Action::Action(Color color, int index) {
  assert(color != Color::kEmpty);
  assert(0 <= index && index <= kResignActionIndex);
  value_ = index + 1;
  value_ *= (color == Color::kBlack ? 1 : -1);
}

Action::Action(Color color, ActionType action_type, int x, int y) {
  assert(color != Color::kEmpty);
  if (action_type == ActionType::kPlay) {
    assert(0 <= x && x < kBoardSize && 0 <= y && y < kBoardSize);
  }
  switch (action_type) {
    case ActionType::kPlay:
      value_ = x * kBoardSize + y + 1;
      break;
    case ActionType::kPass:
      value_ = kPassActionIndex + 1;
      break;
    case ActionType::kCoupon:
      value_ = kCouponActionIndex + 1;
      break;
    case ActionType::kResign:
      value_ = kResignActionIndex + 1;
      break;
  }
  value_ *= (color == Color::kBlack ? 1 : -1);
}

Color Action::get_color() const {
  return value_ > 0 ? Color::kBlack : Color::kWhite;
}

ActionType Action::get_type() const {
  switch (std::abs(value_) - 1) {
    case kPassActionIndex:
      return ActionType::kPass;
    case kCouponActionIndex:
      return ActionType::kCoupon;
    case kResignActionIndex:
      return ActionType::kResign;
    default:
      return ActionType::kPlay;
  }
}

int Action::get_x() const {
  assert(get_index() < kNumBoardPoints);
  return get_index() / kBoardSize;
}

int Action::get_y() const {
  assert(get_index() < kNumBoardPoints);
  return get_index() % kBoardSize;
}

int Action::get_index() const { return std::abs(value_) - 1; }

std::string Action::to_string() const {
  switch (get_type()) {
    case ActionType::kPass:
      return "PASS";
    case ActionType::kCoupon:
      return "COUPON";
    case ActionType::kResign:
      return "RESIGN";
    case ActionType::kPlay: {
      const int col_skip = get_y() >= 8 ? 1 : 0;
      return std::string("PLAY ") +
             (get_color() == Color::kBlack ? "B " : "W ") +
             static_cast<char>('A' + get_y() + col_skip) +
             static_cast<char>('0' + (kBoardSize - get_x()));
    }
  }
  return {};
}

std::string Action::to_gtp_string() const {
  switch (get_type()) {
    case ActionType::kPass:
      return "= PASS\n";
    case ActionType::kCoupon:
      return "= COUPON\n";
    case ActionType::kResign:
      return "= RESIGN\n";
    case ActionType::kPlay: {
      std::string ret = "= ";
      // GTP skips 'I' in column coordinates.
      const int col_skip = get_y() >= 8 ? 1 : 0;
      ret += static_cast<char>('A' + get_y() + col_skip);
      ret += static_cast<char>('0' + (kBoardSize - get_x()));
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
  } else if (get_type() == ActionType::kCoupon) {
    return_string += "zz";
  }
  return_string += "]";
  return return_string;
}

Action Action::from_action(const std::string& s) {
  std::string lower = s;
  std::transform(
      lower.begin(), lower.end(), lower.begin(),
      [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
  std::istringstream iss(lower);
  std::string cmd;
  std::string color_tok;
  std::string move_tok;
  std::string extra_tok;
  if (!(iss >> cmd >> color_tok >> move_tok) || (iss >> extra_tok) ||
      cmd != "play") {
    throw std::invalid_argument("Invalid action: " + s);
  }
  Color c = Color::kEmpty;
  if (color_tok == "b" || color_tok == "black") {
    c = Color::kBlack;
  } else if (color_tok == "w" || color_tok == "white") {
    c = Color::kWhite;
  } else {
    throw std::invalid_argument("Invalid color in action: " + s);
  }
  if (move_tok == "pass") {
    return {c, ActionType::kPass};
  }
  if (move_tok == "coupon") {
    return {c, ActionType::kCoupon};
  }
  if (move_tok == "resign") {
    return {c, ActionType::kResign};
  }
  if (move_tok.size() != 2) {
    throw std::invalid_argument("Invalid coordinate in action: " + s);
  }
  const char col_ch = move_tok[0];
  const char row_ch = move_tok[1];
  if (col_ch < 'a' || col_ch > 'j' || col_ch == 'i' || row_ch < '1' ||
      row_ch > '9') {
    throw std::invalid_argument("Out-of-range coordinate in action: " + s);
  }
  const int x = kBoardSize - (row_ch - '0');
  const int y = (col_ch < 'i') ? (col_ch - 'a') : (col_ch - 'b');
  return {c, ActionType::kPlay, x, y};
}

}  // namespace game
