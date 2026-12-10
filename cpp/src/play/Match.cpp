#include "play/Match.h"

#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <utility>

#include "game/Action.h"
#include "game/GameState.h"
#include "game/game_defs.h"
#include "player/AbstractPlayer.h"

Match::Match(std::shared_ptr<AbstractPlayer> black,
             std::shared_ptr<AbstractPlayer> white)
    : players_{std::move(white), std::move(black)}, gen_(rd_()) {}

float Match::run(int game_id) {
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  const float random_pct = dist(gen_);
  std::string sgf_string =
      "(;GM[1]FF[4]CA[UTF-8]AP[CGoban:3]ST[2]\nRU[AGA]"
      "SZ[9]KM[7.50]\nPW[White]PB[Black]\n";
  game::GameState state;
  std::string temp_string;
  int black_resign_moves = 0;
  int white_resign_moves = 0;
  while (!state.done()) {
    const game::Color turn = state.get_turn();
    const int turn_index = (turn == game::Color::kBlack) ? 1 : 0;

    if ((black_resign_moves >= kResignConsecutiveMoves ||
         white_resign_moves >= kResignConsecutiveMoves) &&
        random_pct > kNoResignPct) {
      state.move(game::Action(turn, game::ActionType::kResign));
    } else {
      const game::Action move =
          players_[turn_index]->get_move(state, &temp_string);
      const float winrate = players_[turn_index]->get_wr(state);
      if (winrate > (1.0f - kResignThreshold)) {
        ++white_resign_moves;
      } else {
        white_resign_moves = 0;
      }
      if (winrate < kResignThreshold) {
        ++black_resign_moves;
      } else {
        black_resign_moves = 0;
      }
      state.move(move);
      sgf_string += move.to_sgf_string() + temp_string;
    }
  }
  if (state.winner() == game::Color::kBlack) {
    sgf_string += "RE[B+R])";
  } else {
    sgf_string += "RE[W+R])";
  }
  players_[0]->reset();
  players_[1]->reset();
  std::ofstream outfile(std::to_string(game_id) + ".sgf");
  outfile << sgf_string;
  outfile.close();

  return state.score();
}
