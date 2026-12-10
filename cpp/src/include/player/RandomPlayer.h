#ifndef ROOST_PLAYER_RANDOMPLAYER_H_
#define ROOST_PLAYER_RANDOMPLAYER_H_

#include <random>

#include "game/Action.h"
#include "game/GameState.h"
#include "player/AbstractPlayer.h"

class RandomPlayer : public AbstractPlayer {
 public:
  RandomPlayer();
  game::Action get_move(game::GameState state) override;

 private:
  std::random_device rd_;
  std::mt19937 gen_;
};

#endif  // ROOST_PLAYER_RANDOMPLAYER_H_
