#include <array>
#include <cstddef>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "game/Action.h"
#include "game/GameState.h"
#include "game/game_defs.h"
#include "player/Evaluator.h"

namespace {

void PrintStateJson(const game::GameState& state) {
  std::cout << std::setprecision(9);
  std::cout << "{\"done\":" << (state.done() ? "true" : "false") << ",\"turn\":"
            << (state.done() ? 0 : static_cast<int>(state.get_turn()))
            << ",\"winner\":" << static_cast<int>(state.winner())
            << ",\"turns\":" << state.get_num_turns()
            << ",\"passes\":" << state.get_passes()
            << ",\"remaining\":" << state.get_remaining_coupons()
            << ",\"top\":" << state.get_top_coupon()
            << ",\"step\":" << state.get_coupon_step()
            << ",\"coupon_diff\":" << state.get_coupon_score_diff()
            << ",\"score\":" << state.score();
  const std::pair<int, int> ko = state.get_ko_point();
  std::cout << ",\"ko\":[" << ko.first << "," << ko.second << "],\"board\":[";
  const game::Color* board = state.get_board(0);
  for (int i = 0; i < game::kNumBoardPoints; ++i) {
    if (i > 0) {
      std::cout << ',';
    }
    std::cout << static_cast<int>(board[i]);
  }
  std::cout << "],\"legal\":[";
  const std::vector<int>* legal = state.get_legal_action_indexes();
  if (legal != nullptr) {
    for (std::size_t i = 0; i < legal->size(); ++i) {
      if (i > 0) {
        std::cout << ',';
      }
      std::cout << (*legal)[i];
    }
  }
  std::cout << "]}\n" << std::flush;
}

void PrintFeaturesJson(const game::GameState& state) {
  constexpr std::size_t kTotalFloats =
      static_cast<std::size_t>(game::kInputChannels) *
      static_cast<std::size_t>(game::kNumBoardPoints);
  std::array<float, kTotalFloats> buf{};
  EncodeFeatures(state, buf.data());
  std::cout << std::setprecision(9) << "{\"features\":[";
  for (std::size_t i = 0; i < kTotalFloats; ++i) {
    if (i > 0) {
      std::cout << ',';
    }
    std::cout << buf[i];
  }
  std::cout << "]}\n" << std::flush;
}

}  // namespace

int main() {
  game::GameState state;
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream iss(line);
    std::string cmd;
    if (!(iss >> cmd)) {
      continue;
    }
    try {
      if (cmd == "NEW") {
        float komi = 7.5f;
        game::CouponConfig cfg;
        if (!(iss >> komi >> cfg.top_coupon >> cfg.coupon_step >>
              cfg.num_coupons)) {
          std::cout << "{\"error\":\"bad NEW arguments\"}\n" << std::flush;
          continue;
        }
        state = game::GameState(komi, cfg);
        PrintStateJson(state);
      } else if (cmd == "MOVE") {
        int idx = -1;
        if (!(iss >> idx) || state.done() || idx < 0 ||
            idx > game::kResignActionIndex) {
          std::cout << "{\"error\":\"bad MOVE argument\"}\n" << std::flush;
          continue;
        }
        state.move(game::Action(state.get_turn(), idx));
        PrintStateJson(state);
      } else if (cmd == "ENCODE") {
        PrintFeaturesJson(state);
      } else if (cmd == "QUIT") {
        break;
      } else {
        std::cout << "{\"error\":\"unknown command\"}\n" << std::flush;
      }
    } catch (const std::exception& e) {
      std::cout << R"({"error":")" << e.what() << "\"}\n" << std::flush;
    }
  }
  return 0;
}
