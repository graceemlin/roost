#ifndef ROOST_PLAYER_MCTSPLAYER_H_
#define ROOST_PLAYER_MCTSPLAYER_H_

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <random>
#include <span>
#include <string>
#include <type_traits>
#include <unordered_map>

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
    std::array<std::int16_t, game::kNumActions> virtual_loss{};
    std::int16_t node_virtual_loss = 0;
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
    // Turn count at first insertion; used to prune strictly older turns.
    int inserted_turn = 0;
  };
  static_assert(std::is_trivially_copyable_v<MCTSNode>);

 public:
  // Compact transposition-table key matching GameState equality and hash
  // semantics (ignoring turn count) without history boards or union-find data.
  struct StateKey {
    std::size_t cached_hash = 0;
    std::int64_t top_coupon_millis = 0;
    std::int64_t coupon_step_millis = 0;
    std::int64_t coupon_score_diff_millis = 0;
    std::int64_t komi_millis = 0;
    int remaining_coupons = 0;
    int passes = 0;
    std::array<game::Color, game::kNumBoardPoints> board{};
    std::int8_t ko_row = -1;
    std::int8_t ko_col = -1;
    game::Color turn = game::Color::kEmpty;
    game::Color winner = game::Color::kEmpty;
    bool done = false;
    bool pass_legal = false;

    [[nodiscard]] bool operator==(const StateKey& other) const {
      return done == other.done && turn == other.turn &&
             winner == other.winner && passes == other.passes &&
             pass_legal == other.pass_legal && ko_row == other.ko_row &&
             ko_col == other.ko_col &&
             remaining_coupons == other.remaining_coupons &&
             top_coupon_millis == other.top_coupon_millis &&
             coupon_step_millis == other.coupon_step_millis &&
             coupon_score_diff_millis == other.coupon_score_diff_millis &&
             komi_millis == other.komi_millis && board == other.board;
    }
  };

  struct StateKeyHash {
    std::size_t operator()(const StateKey& key) const noexcept {
      return key.cached_hash;
    }
  };

  static StateKey MakeStateKey(const game::GameState& state);
  // Returns a view into state's legal actions or scratch. Delete rvalue
  // overloads so the span cannot dangle past a temporary GameState.
  [[nodiscard]] std::span<const int> GetSearchActions(
      const game::GameState& state,
      std::array<int, game::kNumActions>* scratch) const;
  std::span<const int> GetSearchActions(
      game::GameState&& state,
      std::array<int, game::kNumActions>* scratch) const = delete;
  std::span<const int> GetSearchActions(
      const game::GameState&& state,
      std::array<int, game::kNumActions>* scratch) const = delete;

  enum class EarlyStop { kDisabled, kEnabled };

  // Requires an Evaluator safe for concurrent Evaluate() calls when
  // num_search_threads > 1.
  explicit MCTSPlayer(std::shared_ptr<Evaluator> evaluator, int playouts = 250,
                      bool eval_mode = false, bool use_pcr = false,
                      int pcr_small = 0, int pcr_big = 0,
                      float c_score = kDefaultScoreUtilityWeight,
                      bool score_only = false, int min_pass_stones = 0,
                      float c_score_dynamic = 0.0f, int num_search_threads = 1,
                      EarlyStop early_stop = EarlyStop::kDisabled);

  MCTSPlayer(const MCTSPlayer&) = delete;
  MCTSPlayer& operator=(const MCTSPlayer&) = delete;
  MCTSPlayer(MCTSPlayer&&) = delete;
  MCTSPlayer& operator=(MCTSPlayer&&) = delete;

  game::Action get_move(game::GameState state,
                        std::string* playout_log) override;
  game::Action get_move(game::GameState state) override;
  EvalResult eval_state(game::GameState state,
                        std::string* playout_log) override;
  float get_wr(game::GameState state) override;
  float get_score_mean(game::GameState state) override;
  void reset() override;
  void set_playouts(int playouts) override;
  double get_eval_time() override;
  // Returns the sum of absolute virtual-loss counters across cached nodes.
  [[nodiscard]] int total_virtual_loss() const;

 private:
  struct BackupResult {
    float win_value = 0.0f;
    float total_score = 0.0f;
  };

  struct PathStep {
    MCTSNode* node = nullptr;
    int action_idx = -1;
  };

  static bool CanStopEarly(const MCTSNode& root,
                           std::span<const int> legal_actions,
                           int remaining_playouts);
  static float ComputeUtility(float win_value, float total_score_points,
                              float c_score, bool score_only = false);
  static MCTSNode BuildExpandedNode(const game::GameState& state,
                                    std::span<const int> legal_actions,
                                    const Evaluator::Evaluation& eval);
  static void ApplyBackupStep(MCTSNode* node, int action_idx,
                              const BackupResult& result);
  // Static utility plus the root-centered dynamic score term (if enabled).
  [[nodiscard]] float SearchUtility(float win_value,
                                    float total_score_points) const;
  [[nodiscard]] int SelectAction(const game::GameState& state,
                                 const MCTSNode& node,
                                 std::span<const int> legal_actions,
                                 int depth) const;
  game::Action GetMoveInternal(game::GameState state, std::string* playout_log,
                               EarlyStop early_stop);
  BackupResult Visit(const game::GameState& state, int depth = 0);
  void RunParallelPlayouts(const game::GameState& root_state,
                           const MCTSNode* root,
                           std::span<const int> root_legal_actions,
                           int child_visit_budget, int workers,
                           EarlyStop early_stop);
  void RunParallelWorker(const game::GameState& root_state,
                         const MCTSNode* root,
                         std::span<const int> root_legal_actions,
                         int child_visit_budget, EarlyStop early_stop,
                         std::atomic<int>* next_playout,
                         int* completed_playouts,
                         std::atomic<bool>* stop_requested);
  void ApplyDirichletNoise(const game::GameState& state);

  std::shared_ptr<Evaluator> evaluator_;
  std::unordered_map<StateKey, MCTSNode, StateKeyHash> map_;
  mutable std::mutex tree_mutex_;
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
  int num_search_threads_;
  EarlyStop early_stop_ = EarlyStop::kDisabled;
  // Root expected score (points, Black view) frozen at the start of each
  // get_move search; the center of the dynamic score utility.
  float score_center_ = 0.0f;
  double eval_time_ = 0.0;
};

#endif  // ROOST_PLAYER_MCTSPLAYER_H_
