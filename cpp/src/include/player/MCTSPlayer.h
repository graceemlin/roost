#ifndef ROOST_PLAYER_MCTSPLAYER_H_
#define ROOST_PLAYER_MCTSPLAYER_H_

#include <array>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "game/Action.h"
#include "game/GameState.h"
#include "game/game_defs.h"
#include "player/AbstractPlayer.h"
#include "player/Evaluator.h"
#include "player/MCTS_defs.h"

class MCTSPlayer : public AbstractPlayer {
  struct MCTSNode {
    // Counts and stats for each child action index (0..kNumActions-1).
    std::array<int, game::kNumActions> visit_counts{};
    std::array<float, game::kNumActions> q_win{};
    std::array<float, game::kNumActions> q_score{};
    std::array<float, game::kNumActions> priors{};
    // Aggregate visit count, mean win value [-1, 1], and mean total final
    // score in points (Black's perspective) for this node.
    int total_visits = 0;
    float mean_win = 0.0f;
    float mean_score = 0.0f;
    // Raw evaluator leaf prediction saved at expansion for uncorrupted FPU.
    float nn_win = 0.0f;
    float nn_score = 0.0f;
  };

 public:
  explicit MCTSPlayer(std::shared_ptr<Evaluator> evaluator, int playouts = 250,
                      bool eval_mode = false, bool use_pcr = false,
                      int pcr_small = 0, int pcr_big = 0,
                      float c_score = kDefaultScoreUtilityWeight,
                      bool score_only = false, int min_pass_stones = 0,
                      float c_score_dynamic = 0.0f);

  game::Action get_move(game::GameState state,
                        std::string* playout_log) override;
  game::Action get_move(game::GameState state) override;
  float get_wr(game::GameState state) override;
  float get_score_mean(game::GameState state) override;
  void reset() override;
  double get_eval_time() override;

 private:
  struct BackupResult {
    float win_value = 0.0f;
    float total_score = 0.0f;
  };

  static float ComputeUtility(float win_value, float total_score_points,
                              float c_score, bool score_only = false);
  // Static utility plus the root-centered dynamic score term (if enabled).
  [[nodiscard]] float SearchUtility(float win_value,
                                    float total_score_points) const;
  [[nodiscard]] std::vector<int> GetSearchActions(
      const game::GameState& state) const;
  BackupResult Visit(const game::GameState& state, int depth = 0);
  void ApplyDirichletNoise(const game::GameState& state);

  std::shared_ptr<Evaluator> evaluator_;
  std::unordered_map<game::GameState, MCTSNode> map_;
  std::random_device rd_;
  std::mt19937 gen_;
  int playouts_;
  bool eval_mode_;
  bool use_pcr_;
  int pcr_small_;
  int pcr_big_;
  float c_score_;
  bool score_only_;
  int min_pass_stones_;
  float c_score_dynamic_;
  // Root expected score (points, Black view) frozen at the start of each
  // get_move search; the center of the dynamic score utility.
  float score_center_ = 0.0f;
  double eval_time_ = 0.0;
};

#endif  // ROOST_PLAYER_MCTSPLAYER_H_
