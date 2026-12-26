#include "player/RandomPlayer.h"

#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>

#include "game/Action.h"
#include "game/GameState.h"

RandomPlayer::RandomPlayer() : gen_(rd_()) {}

game::Action RandomPlayer::get_move(game::GameState state) {
  if (state.done()) {
    throw std::logic_error("RandomPlayer::get_move called on finished game");
  }
  const std::vector<int>* const legal_move_indexes =
      state.get_legal_action_indexes();
  if (legal_move_indexes == nullptr || legal_move_indexes->empty()) {
    throw std::logic_error("RandomPlayer has no legal actions");
  }
  std::uniform_int_distribution<std::size_t> dist(
      0, legal_move_indexes->size() - 1);
  return {state.get_turn(), (*legal_move_indexes)[dist(gen_)]};
}
