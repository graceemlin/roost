#include "player/MCTSPlayer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "game/Action.h"
#include "game/GameState.h"
#include "game/game_defs.h"
#include "player/Evaluator.h"
#include "player/MCTS_defs.h"

namespace {
static_assert(kMaxSearchThreads * game::kMaxGameLength <=
                  std::numeric_limits<std::int16_t>::max(),
              "virtual_loss counter must fit in int16_t");

static_assert(std::is_trivially_copyable_v<MCTSPlayer::StateKey>);
static_assert(game::kBoardSize <= 127);

int CountBoardStones(const game::GameState& state) {
  const game::Color* board = state.get_board(0);
  int count = 0;
  for (int i = 0; i < game::kNumBoardPoints; ++i) {
    if (board[i] != game::Color::kEmpty) {
      ++count;
    }
  }
  return count;
}

float TerminalWinValue(const game::GameState& state) {
  return state.winner() == game::Color::kBlack
             ? 1.0f
             : (state.winner() == game::Color::kWhite ? -1.0f : 0.0f);
}

class ThreadJoinGuard {
 public:
  // Caller keeps threads alive until this guard runs its destructor.
  explicit ThreadJoinGuard(std::vector<std::thread>& threads)
      : threads_(threads) {}
  ThreadJoinGuard(const ThreadJoinGuard&) = delete;
  ThreadJoinGuard& operator=(const ThreadJoinGuard&) = delete;
  ~ThreadJoinGuard() {
    for (std::thread& worker : threads_) {
      if (worker.joinable()) {
        worker.join();
      }
    }
  }

 private:
  std::vector<std::thread>& threads_;
};

}  // namespace

MCTSPlayer::StateKey MCTSPlayer::MakeStateKey(const game::GameState& state) {
  StateKey key;
  key.cached_hash = state.hash();
  key.done = state.done();
  // Black starts at turn 0 and every move flips turn_ by one ply.
  if (key.done) {
    key.turn = (state.get_num_turns() % 2 == 0) ? game::Color::kBlack
                                                : game::Color::kWhite;
    key.winner = state.winner();
  } else {
    key.turn = state.get_turn();
    key.winner = game::Color::kEmpty;
  }
  key.passes = state.get_passes();
  key.remaining_coupons = state.get_remaining_coupons();
  key.pass_legal = key.remaining_coupons <= 0 || state.get_top_coupon() <= 0.0f;
  const std::pair<int, int> ko = state.get_ko_point();
  key.ko_row = static_cast<std::int8_t>(ko.first);
  key.ko_col = static_cast<std::int8_t>(ko.second);
  if (key.remaining_coupons > 0) {
    key.top_coupon_millis = game::QuantizeMillis(state.get_top_coupon());
    key.coupon_step_millis = game::QuantizeMillis(state.get_coupon_step());
  }
  key.coupon_score_diff_millis =
      game::QuantizeMillis(state.get_coupon_score_diff());
  key.komi_millis = game::QuantizeMillis(state.get_komi());
  std::copy_n(state.get_board(0), game::kNumBoardPoints, key.board.begin());
  return key;
}

MCTSPlayer::MCTSPlayer(std::shared_ptr<Evaluator> evaluator, const int playouts,
                       const bool eval_mode, const bool use_pcr,
                       const int pcr_small, const int pcr_big,
                       const float c_score, const bool score_only,
                       const int min_pass_stones, const float c_score_dynamic,
                       const int num_search_threads, const EarlyStop early_stop)
    : evaluator_(std::move(evaluator)),
      gen_(rd_()),
      playouts_(playouts),
      eval_mode_(eval_mode),
      use_pcr_(use_pcr),
      pcr_small_(pcr_small),
      pcr_big_(pcr_big),
      c_score_(c_score),
      score_only_(score_only),
      min_pass_stones_(min_pass_stones),
      c_score_dynamic_(c_score_dynamic),
      num_search_threads_(num_search_threads),
      early_stop_(early_stop) {
  if (evaluator_ == nullptr) {
    throw std::invalid_argument("MCTSPlayer requires a non-null evaluator");
  }
  if (!std::isfinite(c_score_) || c_score_ < 0.0f) {
    throw std::invalid_argument("c_score must be finite and non-negative");
  }
  if (!std::isfinite(c_score_dynamic_) || c_score_dynamic_ < 0.0f) {
    throw std::invalid_argument(
        "c_score_dynamic must be finite and non-negative");
  }
  if (min_pass_stones_ < 0 || min_pass_stones_ > game::kNumBoardPoints) {
    throw std::invalid_argument(
        "min_pass_stones must be in [0, kNumBoardPoints]");
  }
  if (num_search_threads_ < 1 || num_search_threads_ > kMaxSearchThreads) {
    throw std::invalid_argument(
        "num_search_threads must be in [1, kMaxSearchThreads]");
  }
}

float MCTSPlayer::ComputeUtility(float win_value, float total_score_points,
                                 float c_score, bool score_only) {
  if (score_only) {
    return total_score_points / kScoreUtilityScale;
  }
  if (c_score == 0.0f) {
    return win_value;
  }
  return win_value +
         c_score * std::tanh(total_score_points / kScoreUtilityScale);
}

float MCTSPlayer::SearchUtility(float win_value,
                                float total_score_points) const {
  float utility =
      ComputeUtility(win_value, total_score_points, c_score_, score_only_);
  if (!score_only_ && c_score_dynamic_ > 0.0f) {
    utility +=
        c_score_dynamic_ * std::tanh((total_score_points - score_center_) /
                                     kDynamicScoreUtilityScale);
  }
  return utility;
}

std::span<const int> MCTSPlayer::GetSearchActions(
    const game::GameState& state,
    std::array<int, game::kNumActions>* scratch) const {
  assert(scratch != nullptr);
  const std::vector<int>* legal = state.get_legal_action_indexes();
  if (legal == nullptr) {
    return {};
  }
  assert(legal->size() <= scratch->size());
  if (min_pass_stones_ <= 0 || legal->size() <= 1 ||
      CountBoardStones(state) >= min_pass_stones_) {
    return *legal;
  }
  std::size_t count = 0;
  for (const int idx : *legal) {
    if (idx != game::kPassActionIndex) {
      (*scratch)[count++] = idx;
    }
  }
  if (count == 0) {
    return *legal;
  }
  return {scratch->data(), count};
}

bool MCTSPlayer::CanStopEarly(const MCTSNode& root,
                              const std::span<const int> legal_actions,
                              const int remaining_playouts) {
  if (remaining_playouts <= 0) {
    return true;
  }
  int best = 0;
  int second_best = 0;
  for (const int legal_idx : legal_actions) {
    const int visits = root.visit_counts[legal_idx];
    if (visits >= best) {
      second_best = best;
      best = visits;
    } else if (visits > second_best) {
      second_best = visits;
    }
  }
  return static_cast<std::int64_t>(second_best) + remaining_playouts < best;
}

game::Action MCTSPlayer::get_move(game::GameState state,
                                  std::string* playout_log) {
  const EarlyStop early_stop =
      (eval_mode_ && early_stop_ == EarlyStop::kEnabled) ? EarlyStop::kEnabled
                                                         : EarlyStop::kDisabled;
  return GetMoveInternal(std::move(state), playout_log, early_stop);
}

game::Action MCTSPlayer::GetMoveInternal(game::GameState state,
                                         std::string* const playout_log,
                                         const EarlyStop early_stop) {
  if (state.done()) {
    throw std::logic_error("get_move called on finished game");
  }
  // Expand a new root first so score_center_ freezes at the root's expected
  // score before child selection starts.
  const StateKey root_key = MakeStateKey(state);
  auto root_it = map_.find(root_key);
  const bool fresh_root = (root_it == map_.end());
  if (fresh_root) {
    Visit(state);
    root_it = map_.find(root_key);
    if (root_it == map_.end()) {
      throw std::logic_error("map_ does not contain root state");
    }
  }
  // C++20 std::unordered_map keeps element references valid across inserts,
  // rehashes, and erasures of other keys. Never use root_it after this line.
  const MCTSNode& root = root_it->second;
  score_center_ = root.mean_score;

  // Apply root noise before the first child visit on both fresh and reused
  // roots, and count the budget in added child visits. Omit C[...] on small
  // PCR searches so reused roots do not leak small searches into shards.
  bool log_playouts = true;
  int child_visit_budget = 0;
  if (!eval_mode_ && use_pcr_) {
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    if (dist(gen_) < kPcrProbability) {
      ApplyDirichletNoise(state);
      child_visit_budget = pcr_big_;
    } else {
      log_playouts = false;
      child_visit_budget = pcr_small_;
    }
  } else {
    if (!eval_mode_) {
      ApplyDirichletNoise(state);
    }
    child_visit_budget = playouts_;
  }
  std::array<int, game::kNumActions> action_scratch;
  const std::span<const int> legal_actions =
      GetSearchActions(state, &action_scratch);

  const int workers = std::min(num_search_threads_, child_visit_budget);
  if (workers <= 1) {
    for (int i = 0; i < child_visit_budget; ++i) {
      Visit(state);
      if (early_stop == EarlyStop::kEnabled &&
          CanStopEarly(root, legal_actions, child_visit_budget - i - 1)) {
        break;
      }
    }
  } else {
    RunParallelPlayouts(state, &root, legal_actions, child_visit_budget,
                        workers, early_stop);
  }

  if (playout_log != nullptr) {
    if (log_playouts) {
      *playout_log = "C[";
      for (const int legal_idx : legal_actions) {
        if (root.visit_counts[legal_idx] > 0) {
          *playout_log += std::to_string(legal_idx) + ' ' +
                          std::to_string(root.visit_counts[legal_idx]) + ",";
        }
      }
      *playout_log += "]\n";
    } else {
      playout_log->clear();
    }
  }

  // Prune older turns while keeping the active root, even when it transposed
  // to a cached key inserted at an earlier turn.
  const int root_turn = state.get_num_turns();
  std::erase_if(map_, [&root_key, root_turn](const auto& item) {
    const auto& [key, info] = item;
    return !(key == root_key) && info.inserted_turn < root_turn;
  });

  constexpr int kMaxPolicyIdx = game::kNumActions - 1;
  if (!eval_mode_ && state.get_num_turns() < kTemp0MoveNumTrain) {
    int total_visits = 0;
    for (const int legal_idx : legal_actions) {
      total_visits += root.visit_counts[legal_idx];
    }
    if (total_visits > 0) {
      std::uniform_int_distribution<> dist(1, total_visits);
      const int vis_num = dist(gen_);
      int counter = 0;
      for (const int legal_idx : legal_actions) {
        counter += root.visit_counts[legal_idx];
        if (counter >= vis_num) {
          assert(0 <= legal_idx && legal_idx <= kMaxPolicyIdx);
          return {state.get_turn(), legal_idx};
        }
      }
    }
  }

  const float sign = (state.get_turn() == game::Color::kBlack) ? 1.0f : -1.0f;
  int best_action_idx = -1;
  int max_visits = -1;
  float best_tie = -std::numeric_limits<float>::infinity();
  for (const int legal_idx : legal_actions) {
    const int visits = root.visit_counts[legal_idx];
    const float tie_score = visits > 0
                                ? sign * SearchUtility(root.q_win[legal_idx],
                                                       root.q_score[legal_idx])
                                : root.priors[legal_idx];
    if (visits > max_visits || (visits == max_visits && tie_score > best_tie)) {
      best_action_idx = legal_idx;
      max_visits = visits;
      best_tie = tie_score;
    }
  }
  if (best_action_idx < 0 || best_action_idx > kMaxPolicyIdx) {
    throw std::logic_error("invalid best action chosen");
  }
  return {state.get_turn(), best_action_idx};
}

game::Action MCTSPlayer::get_move(game::GameState state) {
  return get_move(std::move(state), nullptr);
}

AbstractPlayer::EvalResult MCTSPlayer::eval_state(game::GameState state,
                                                  std::string* playout_log) {
  MCTSPlayer scratch(evaluator_, playouts_, eval_mode_, use_pcr_, pcr_small_,
                     pcr_big_, c_score_, score_only_, min_pass_stones_,
                     c_score_dynamic_, num_search_threads_,
                     EarlyStop::kDisabled);
  // Copies map_ (O(tree size)) so eval_state matches genmove without mutating.
  scratch.map_ = map_;
  scratch.score_center_ = score_center_;
  const game::Action best =
      scratch.GetMoveInternal(state, playout_log, EarlyStop::kDisabled);
  return {best, scratch.get_wr(state), scratch.get_score_mean(state)};
}

float MCTSPlayer::get_wr(game::GameState state) {
  const auto it = map_.find(MakeStateKey(state));
  if (it == map_.end()) {
    return 0.5f;
  }
  return (it->second.mean_win + 1.0f) / 2.0f;
}

float MCTSPlayer::get_score_mean(game::GameState state) {
  const auto it = map_.find(MakeStateKey(state));
  if (it == map_.end()) {
    return 0.0f;
  }
  return it->second.mean_score;
}

void MCTSPlayer::reset() { map_.clear(); }

void MCTSPlayer::set_playouts(int playouts) {
  if (playouts < 1) {
    throw std::invalid_argument("playouts must be >= 1");
  }
  playouts_ = playouts;
}

double MCTSPlayer::get_eval_time() { return eval_time_; }

int MCTSPlayer::total_virtual_loss() const {
  const std::lock_guard<std::mutex> lock(tree_mutex_);
  int sum = 0;
  for (const auto& [key, node] : map_) {
    sum += std::abs(static_cast<int>(node.node_virtual_loss));
    for (const std::int16_t vl : node.virtual_loss) {
      sum += std::abs(static_cast<int>(vl));
    }
  }
  return sum;
}

MCTSPlayer::MCTSNode MCTSPlayer::BuildExpandedNode(
    const game::GameState& state, const std::span<const int> legal_actions,
    const Evaluator::Evaluation& eval) {
  constexpr auto kPolicySize = static_cast<std::size_t>(game::kNumActions);
  if (eval.policy.size() != kPolicySize) {
    throw std::invalid_argument(
        "Evaluator returned policy with unexpected length");
  }
  if (!std::isfinite(eval.value) || !std::isfinite(eval.score_mean)) {
    throw std::invalid_argument(
        "Evaluator returned non-finite win value or score mean");
  }

  MCTSNode node;

  // Mask out illegal actions, zero non-finite entries, and normalize priors
  // strictly over legal moves (identical to Python UCTNode.expand).
  float prior_sum = 0.0f;
  for (const int legal_idx : legal_actions) {
    const float raw_p = eval.policy[legal_idx];
    const float p = std::isfinite(raw_p) ? std::max(0.0f, raw_p) : 0.0f;
    node.priors[legal_idx] = p;
    prior_sum += p;
  }
  if (std::isfinite(prior_sum) && prior_sum > 1e-8f) {
    for (const int legal_idx : legal_actions) {
      node.priors[legal_idx] /= prior_sum;
    }
  } else if (!legal_actions.empty()) {
    const float uniform = 1.0f / static_cast<float>(legal_actions.size());
    for (const int legal_idx : legal_actions) {
      node.priors[legal_idx] = uniform;
    }
  }

  // Reconstruct total final score in points (Black perspective) by adding
  // the known off-board lead (coupon_score_diff - komi) back to predicted
  // remaining score (final_area_diff + future_coupon_diff).
  const float total_score = eval.score_mean * game::kScoreScale +
                            (state.get_coupon_score_diff() - state.get_komi());
  if (!std::isfinite(total_score)) {
    throw std::invalid_argument("Evaluator score_mean overflowed finite range");
  }
  node.total_visits = 1;
  node.mean_win = eval.value;
  node.mean_score = total_score;
  node.nn_win = eval.value;
  node.nn_score = total_score;
  node.inserted_turn = state.get_num_turns();
  return node;
}

int MCTSPlayer::SelectAction(const game::GameState& state, const MCTSNode& node,
                             const std::span<const int> legal_actions,
                             const int depth) const {
  int best_action_idx = -1;
  float max_u = -std::numeric_limits<float>::infinity();
  const int effective_total_n = node.total_visits + node.node_virtual_loss;
  const float sqrt_term = std::sqrt(static_cast<float>(effective_total_n));
  float explored_p = 0.0f;
  for (const int legal_idx : legal_actions) {
    if (node.visit_counts[legal_idx] + node.virtual_loss[legal_idx] > 0) {
      explored_p += node.priors[legal_idx];
    }
  }
  const float sign = (state.get_turn() == game::Color::kBlack) ? 1.0f : -1.0f;
  // Anchor FPU to the stronger of the node's raw NN evaluation and its
  // backed-up mean: a single blundering high-prior child cannot drag FPU
  // below raw NN, while an upward turn-flip jump in child evaluations cannot
  // leave FPU stuck below all children and lock out siblings. Use lighter
  // (but non-zero) FPU reduction at root so fast PCR searches explore
  // siblings while still concentrating visits after escaping a blunder.
  const float parent_nn_u = sign * SearchUtility(node.nn_win, node.nn_score);
  const float node_mean_u =
      sign * SearchUtility(node.mean_win, node.mean_score);
  const float fpu_base = std::max(parent_nn_u, node_mean_u);
  const float c_fpu = (depth == 0) ? kMctsRootCfpu : kMctsCfpu;
  float c_fpu_term = fpu_base - c_fpu * std::sqrt(explored_p);
  const float fixed_vl_value = -1.0f - c_score_ - c_score_dynamic_;
  if (!score_only_) {
    c_fpu_term = std::max(c_fpu_term, fixed_vl_value);
  }

  for (const int legal_idx : legal_actions) {
    const int edge_n = node.visit_counts[legal_idx];
    const int edge_vl = node.virtual_loss[legal_idx];
    const int effective_edge_n = edge_n + edge_vl;
    float q_term = c_fpu_term;
    if (edge_n > 0) {
      const float real_q =
          sign * SearchUtility(node.q_win[legal_idx], node.q_score[legal_idx]);
      if (edge_vl > 0) {
        const float edge_vl_value = score_only_
                                        ? (std::min(c_fpu_term, real_q) - 1.0f)
                                        : fixed_vl_value;
        q_term = (real_q * static_cast<float>(edge_n) +
                  edge_vl_value * static_cast<float>(edge_vl)) /
                 static_cast<float>(effective_edge_n);
      } else {
        q_term = real_q;
      }
    } else if (edge_vl > 0) {
      q_term = score_only_ ? (c_fpu_term - 1.0f) : fixed_vl_value;
    } else if (legal_idx == game::kPassActionIndex && state.get_passes() >= 1) {
      // A second consecutive pass ends the game without changing the board,
      // coupon diff, or komi: value it directly from state.score() rather
      // than cloning GameState or falling back to FPU.
      const float terminal_score = state.score();
      float terminal_win = 0.0f;
      if (terminal_score > game::kScoreWinEps) {
        terminal_win = 1.0f;
      } else if (terminal_score < -game::kScoreWinEps) {
        terminal_win = -1.0f;
      }
      q_term = sign * SearchUtility(terminal_win, terminal_score);
    }
    const float u = q_term + kMctsCpuct * node.priors[legal_idx] * sqrt_term /
                                 static_cast<float>(1 + effective_edge_n);
    if (u > max_u) {
      max_u = u;
      best_action_idx = legal_idx;
    }
  }
  if (best_action_idx < 0) {
    throw std::logic_error("invalid mcts action");
  }
  return best_action_idx;
}

void MCTSPlayer::ApplyBackupStep(MCTSNode* const node, const int action_idx,
                                 const BackupResult& result) {
  const int old_edge_n = node->visit_counts[action_idx];
  node->q_win[action_idx] =
      (node->q_win[action_idx] * static_cast<float>(old_edge_n) +
       result.win_value) /
      static_cast<float>(old_edge_n + 1);
  node->q_score[action_idx] =
      (node->q_score[action_idx] * static_cast<float>(old_edge_n) +
       result.total_score) /
      static_cast<float>(old_edge_n + 1);
  node->visit_counts[action_idx] = old_edge_n + 1;

  const int old_n = node->total_visits;
  node->mean_win =
      (node->mean_win * static_cast<float>(old_n) + result.win_value) /
      static_cast<float>(old_n + 1);
  node->mean_score =
      (node->mean_score * static_cast<float>(old_n) + result.total_score) /
      static_cast<float>(old_n + 1);
  node->total_visits = old_n + 1;
}

MCTSPlayer::BackupResult MCTSPlayer::Visit(const game::GameState& state,
                                           const int depth) {
  if (state.done()) {
    return {TerminalWinValue(state), state.score()};
  }

  std::array<int, game::kNumActions> action_scratch;
  const std::span<const int> legal_actions =
      GetSearchActions(state, &action_scratch);
  const StateKey key = MakeStateKey(state);
  const auto it = map_.find(key);
  if (it == map_.end()) {
    const auto start = std::chrono::steady_clock::now();
    const Evaluator::Evaluation eval = evaluator_->Evaluate(state);
    const auto end = std::chrono::steady_clock::now();
    const std::chrono::duration<double> elapsed_seconds = end - start;
    eval_time_ += elapsed_seconds.count();

    MCTSNode node = BuildExpandedNode(state, legal_actions, eval);
    const BackupResult result{node.nn_win, node.nn_score};
    map_.try_emplace(key, std::move(node));
    return result;
  }

  // Rely on C++20 node-based std::unordered_map reference stability: recursive
  // Visit calls only insert (may rehash and invalidate `it`) and never erase,
  // so `node` remains valid across recursion. Never dereference `it` after this
  // line.
  MCTSNode& node = it->second;

  // Guard against rare multi-ply board cycles (e.g., triple ko) in the
  // transposition table where StateKey equality ignores turns_.
  if (depth >= game::kMaxGameLength) {
    return {node.mean_win, node.mean_score};
  }

  const int best_action_idx = SelectAction(state, node, legal_actions, depth);

  game::GameState state_copy = state;
  state_copy.move(game::Action(state.get_turn(), best_action_idx));
  const BackupResult result = Visit(state_copy, depth + 1);
  ApplyBackupStep(&node, best_action_idx, result);
  return result;
}

void MCTSPlayer::RunParallelPlayouts(
    const game::GameState& root_state, const MCTSNode* const root,
    const std::span<const int> root_legal_actions, const int child_visit_budget,
    const int workers, const EarlyStop early_stop) {
  std::vector<std::exception_ptr> errors(static_cast<std::size_t>(workers));
  std::atomic<int> next_playout{0};
  int completed_playouts = 0;  // Guarded by tree_mutex_.
  std::atomic<bool> stop_requested{false};
  {
    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(workers));
    const ThreadJoinGuard join_guard(threads);
    try {
      for (int w = 0; w < workers; ++w) {
        threads.push_back(
            std::thread([this, &root_state, root, root_legal_actions,
                         child_visit_budget, early_stop, &next_playout,
                         &completed_playouts, &stop_requested, &errors, w]() {
              try {
                RunParallelWorker(root_state, root, root_legal_actions,
                                  child_visit_budget, early_stop, &next_playout,
                                  &completed_playouts, &stop_requested);
              } catch (...) {
                errors[static_cast<std::size_t>(w)] = std::current_exception();
                stop_requested.store(true, std::memory_order_relaxed);
              }
            }));
      }
    } catch (...) {
      stop_requested.store(true, std::memory_order_relaxed);
      throw;
    }
  }
  for (const std::exception_ptr& err : errors) {
    if (err != nullptr) {
      std::rethrow_exception(err);
    }
  }
}

void MCTSPlayer::RunParallelWorker(
    const game::GameState& root_state, const MCTSNode* const root,
    const std::span<const int> root_legal_actions, const int child_visit_budget,
    const EarlyStop early_stop, std::atomic<int>* const next_playout,
    int* const completed_playouts, std::atomic<bool>* const stop_requested) {
  class VirtualLossGuard {
   public:
    // Caller keeps mutex and path alive until this guard runs its destructor.
    explicit VirtualLossGuard(std::mutex& mutex, std::vector<PathStep>& path)
        : mutex_(mutex), path_(path) {}
    VirtualLossGuard(const VirtualLossGuard&) = delete;
    VirtualLossGuard& operator=(const VirtualLossGuard&) = delete;

    void Dismiss() noexcept { active_ = false; }

    ~VirtualLossGuard() {
      if (!active_ || path_.empty()) {
        return;
      }
      const std::lock_guard<std::mutex> lock(mutex_);
      for (const PathStep& step : path_) {
        --step.node->virtual_loss[step.action_idx];
        --step.node->node_virtual_loss;
      }
    }

   private:
    std::mutex& mutex_;
    std::vector<PathStep>& path_;
    bool active_ = true;
  };

  std::vector<PathStep> path;
  std::array<int, game::kNumActions> action_scratch;
  auto finish_backup = [&path, root, root_legal_actions, child_visit_budget,
                        early_stop, completed_playouts,
                        stop_requested](const BackupResult& backup) {
    for (auto it = path.rbegin(); it != path.rend(); ++it) {
      --it->node->virtual_loss[it->action_idx];
      --it->node->node_virtual_loss;
      ApplyBackupStep(it->node, it->action_idx, backup);
    }
    ++(*completed_playouts);
    if (early_stop == EarlyStop::kEnabled &&
        CanStopEarly(*root, root_legal_actions,
                     child_visit_budget - *completed_playouts)) {
      stop_requested->store(true, std::memory_order_relaxed);
    }
  };

  while (!stop_requested->load(std::memory_order_relaxed)) {
    const int playout_idx =
        next_playout->fetch_add(1, std::memory_order_relaxed);
    if (playout_idx >= child_visit_budget) {
      break;
    }

    path.clear();
    game::GameState leaf_state = root_state;
    StateKey leaf_key;
    bool needs_eval = false;
    BackupResult result;

    // Declare vl_guard outside every tree_mutex_ lock scope so stack unwinding
    // releases tree_mutex_ before ~VirtualLossGuard acquires it.
    VirtualLossGuard vl_guard(tree_mutex_, path);
    {
      const std::lock_guard<std::mutex> lock(tree_mutex_);
      if (stop_requested->load(std::memory_order_relaxed)) {
        break;
      }
      int depth = 0;
      while (true) {
        if (leaf_state.done()) {
          result = {TerminalWinValue(leaf_state), leaf_state.score()};
          break;
        }
        const StateKey key = MakeStateKey(leaf_state);
        const auto it = map_.find(key);
        if (it == map_.end()) {
          leaf_key = key;
          needs_eval = true;
          break;
        }
        MCTSNode& node = it->second;
        if (depth >= game::kMaxGameLength) {
          result = {node.mean_win, node.mean_score};
          break;
        }
        const std::span<const int> legal_actions =
            GetSearchActions(leaf_state, &action_scratch);
        const int best_action_idx =
            SelectAction(leaf_state, node, legal_actions, depth);
        path.push_back(PathStep{.node = &node, .action_idx = best_action_idx});
        ++node.virtual_loss[best_action_idx];
        ++node.node_virtual_loss;
        leaf_state.move(game::Action(leaf_state.get_turn(), best_action_idx));
        ++depth;
      }
      if (!needs_eval) {
        finish_backup(result);
        vl_guard.Dismiss();
        continue;
      }
    }

    if (stop_requested->load(std::memory_order_relaxed)) {
      break;
    }

    const auto start = std::chrono::steady_clock::now();
    const Evaluator::Evaluation eval = evaluator_->Evaluate(leaf_state);
    const auto end = std::chrono::steady_clock::now();
    const std::chrono::duration<double> elapsed_seconds = end - start;

    const std::span<const int> leaf_legal_actions =
        GetSearchActions(leaf_state, &action_scratch);
    MCTSNode expanded_node =
        BuildExpandedNode(leaf_state, leaf_legal_actions, eval);
    result = {expanded_node.nn_win, expanded_node.nn_score};

    {
      const std::lock_guard<std::mutex> lock(tree_mutex_);
      eval_time_ += elapsed_seconds.count();
      const auto [leaf_it, inserted] =
          map_.try_emplace(leaf_key, std::move(expanded_node));
      if (!inserted) {
        MCTSNode& existing = leaf_it->second;
        const auto old_n = static_cast<float>(existing.total_visits);
        const float next_n = old_n + 1.0f;
        existing.mean_win =
            (existing.mean_win * old_n + result.win_value) / next_n;
        existing.mean_score =
            (existing.mean_score * old_n + result.total_score) / next_n;
        ++existing.total_visits;
      }
      finish_backup(result);
      vl_guard.Dismiss();
    }
  }
}

void MCTSPlayer::ApplyDirichletNoise(const game::GameState& state) {
  if (state.done()) {
    return;
  }
  const auto it = map_.find(MakeStateKey(state));
  if (it == map_.end()) {
    return;
  }
  MCTSNode& node = it->second;
  std::array<int, game::kNumActions> action_scratch;
  const std::span<const int> legal_actions =
      GetSearchActions(state, &action_scratch);
  const std::size_t num_values = legal_actions.size();
  if (num_values == 0) {
    return;
  }
  const float alpha = kDirichletUnscaledAlpha / static_cast<float>(num_values);
  std::gamma_distribution<float> dist(alpha, 1.0f);
  std::vector<float> values;
  values.reserve(num_values);
  float sum = 1e-8f;
  for (std::size_t i = 0; i < num_values; ++i) {
    values.push_back(dist(gen_));
    assert(!std::isnan(values[i]));
    sum += values[i];
  }
  for (std::size_t i = 0; i < num_values; ++i) {
    values[i] /= sum;
    assert(!std::isnan(values[i]));
  }
  const float dirichlet_epsilon =
      eval_mode_ ? kDirichletEpsilonVal : kDirichletEpsilonTrain;
  for (std::size_t i = 0; i < num_values; ++i) {
    const int idx = legal_actions[i];
    assert(!std::isnan(node.priors[idx]));
    node.priors[idx] = (1.0f - dirichlet_epsilon) * node.priors[idx] +
                       dirichlet_epsilon * values[i];
    if (std::isnan(node.priors[idx])) {
      throw std::logic_error("Dirichlet noise generated NaN policy");
    }
  }
}
