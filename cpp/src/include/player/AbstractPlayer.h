#ifndef ROOST_PLAYER_ABSTRACTPLAYER_H_
#define ROOST_PLAYER_ABSTRACTPLAYER_H_

#include <stdexcept>
#include <string>
#include <utility>

#include "game/Action.h"
#include "game/GameState.h"

class AbstractPlayer {
 public:
  struct EvalResult {
    game::Action best_move{game::Color::kBlack, game::ActionType::kPass};
    float winrate = 0.5f;
    float score_mean = 0.0f;
  };

  AbstractPlayer() = default;
  virtual ~AbstractPlayer() = default;

  virtual float get_wr(game::GameState /*state*/) { return 0.0f; }
  virtual float get_score_mean(game::GameState /*state*/) { return 0.0f; }
  virtual double get_eval_time() { return 0.0; }
  virtual game::Action get_move(game::GameState state, std::string* /*log*/) {
    return get_move(std::move(state));
  }
  virtual game::Action get_move(game::GameState state) = 0;
  // Evaluates state without changing player tree or RNG state when overridden.
  virtual EvalResult eval_state(game::GameState state,
                                std::string* playout_log) {
    const game::Action best = get_move(state, playout_log);
    return {best, get_wr(state), get_score_mean(state)};
  }
  virtual void reset() {}
  virtual void set_playouts(int /*playouts*/) {
    throw std::logic_error("set_playouts is not supported");
  }
};

#endif  // ROOST_PLAYER_ABSTRACTPLAYER_H_
