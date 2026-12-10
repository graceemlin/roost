#ifndef ROOST_PLAYER_ABSTRACTPLAYER_H_
#define ROOST_PLAYER_ABSTRACTPLAYER_H_

#include <string>
#include <utility>

#include "game/Action.h"
#include "game/GameState.h"

class AbstractPlayer {
 public:
  AbstractPlayer() = default;
  virtual ~AbstractPlayer() = default;

  virtual float get_wr(game::GameState /*state*/) { return 0.0f; }
  virtual float get_score_mean(game::GameState /*state*/) { return 0.0f; }
  virtual double get_eval_time() { return 0.0; }
  virtual game::Action get_move(game::GameState state, std::string* /*log*/) {
    return get_move(std::move(state));
  }
  virtual game::Action get_move(game::GameState state) = 0;
  virtual void reset() {}
};

#endif  // ROOST_PLAYER_ABSTRACTPLAYER_H_
