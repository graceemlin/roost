#include "player/RandomPlayer.h"

#include <random>
#include <vector>

#include "game/Action.h"
#include "game/GameState.h"

RandomPlayer::RandomPlayer() : gen_(rd_()) {}

game::Action RandomPlayer::get_move(game::GameState state) {
  const std::vector<int>& legal_move_indexes =
      *state.get_legal_action_indexes();
  std::uniform_int_distribution<int> dist(
      0, static_cast<int>(legal_move_indexes.size()) - 1);
  return {state.get_turn(), legal_move_indexes[dist(gen_)]};
}
