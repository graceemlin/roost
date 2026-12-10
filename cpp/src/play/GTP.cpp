#include "play/GTP.h"

#include <algorithm>
#include <cctype>
#include <exception>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "game/Action.h"
#include "game/GameState.h"
#include "game/game_defs.h"
#include "player/AbstractPlayer.h"

GTP::GTP(std::shared_ptr<AbstractPlayer> engine) : engine_(std::move(engine)) {}

void GTP::run() {
  try {
    game::GameState s(7.5f);
    bool done = false;
    std::string input_str;
    std::string playout_log;
    while (!done) {
      std::cerr << s.to_string() << "\n";
      if (!std::getline(std::cin, input_str)) {
        break;
      }
      std::cerr << "received: " << input_str << '\n';
      std::transform(
          input_str.begin(), input_str.end(), input_str.begin(),
          [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
      if (input_str == "genmove b") {
        if (s.get_turn() != game::Color::kBlack) {
          throw std::logic_error("invalid genmove turn");
        }
        const game::Action a = engine_->get_move(s, &playout_log);
        std::cout << a.to_gtp_string() << '\n' << std::flush;
        std::cerr << playout_log;
        s.move(a);
      } else if (input_str == "genmove w") {
        if (s.get_turn() != game::Color::kWhite) {
          throw std::logic_error("invalid genmove turn");
        }
        const game::Action a = engine_->get_move(s, &playout_log);
        std::cout << a.to_gtp_string() << '\n' << std::flush;
        std::cerr << playout_log;
        s.move(a);
      } else if (input_str.substr(0, 8) == "kgs-chat") {
        std::istringstream ss(input_str);
        std::string word;
        std::vector<std::string> input_str_list;
        while (ss >> word) {
          input_str_list.push_back(word);
        }
        if (input_str_list.size() > 3 && input_str_list[3] == "wr") {
          std::cout << "= winrate (for black) is " << engine_->get_wr(s) * 100
                    << "\n\n"
                    << std::flush;
        } else {
          std::cout << "= Roost GTP engine active.\n\n" << std::flush;
        }
      } else if (input_str.substr(0, 4) == "play") {
        s.move(game::Action::from_action(input_str));
        std::cout << "=\n\n" << std::flush;
      } else if (input_str == "final_score") {
        std::cout << ((s.score() > 0) ? "= B+0.5\n\n" : "= W+0.5\n\n")
                  << std::flush;
      } else if (input_str == "list_commands") {
        std::cout << "= genmove\nkomi\nplay\nclear_board\nkgs-chat\n\n"
                  << std::flush;
      } else if (input_str == "quit") {
        done = true;
        std::cout << "=\n\n" << std::flush;
      } else if (input_str == "clear_board") {
        s = game::GameState(7.5f);
        std::cout << "=\n\n" << std::flush;
      } else {
        std::cout << "=\n\n" << std::flush;
      }
    }
  } catch (const std::exception& e) {
    std::cerr << "Game crashed; error: " << e.what() << "\n";
  }
}
