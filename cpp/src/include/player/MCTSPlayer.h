#ifndef ROOST_PLAYER_MCTSPLAYER_H_
#define ROOST_PLAYER_MCTSPLAYER_H_

#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "game/Action.h"
#include "game/GameState.h"
#include "player/AbstractPlayer.h"
#include "player/Evaluator.h"

class MCTSPlayer : public AbstractPlayer {
  struct MCTSNode {
    // Counts and stats for each child action index.
    std::vector<int> visit_counts;
    std::vector<float> q_values;
    std::vector<float> priors;
    // Aggregate visit count and mean value for this node.
    int total_visits = 0;
    float mean_value = 0.0f;
  };

 public:
  explicit MCTSPlayer(std::shared_ptr<Evaluator> evaluator, int playouts = 250,
                      bool eval_mode = false, bool use_pcr = false,
                      int pcr_small = 0, int pcr_big = 0);

  game::Action get_move(game::GameState state,
                        std::string* playout_log) override;
  game::Action get_move(game::GameState state) override;
  float get_wr(game::GameState state) override;
  void reset() override;
  double get_eval_time() override;

 private:
  float visit(const game::GameState& state);
  void apply_dirichlet_noise_(const game::GameState& state);

  std::shared_ptr<Evaluator> evaluator_;
  std::unordered_map<game::GameState, MCTSNode> map_;
  std::random_device rd_;
  std::mt19937 gen_;
  int playouts_;
  bool eval_mode_;
  bool use_pcr_;
  int pcr_small_;
  int pcr_big_;
  double eval_time_;
};

#endif  // ROOST_PLAYER_MCTSPLAYER_H_
